#include <hip/hip_runtime.h>

#include <atomic>
#include <mutex>
#include <queue>
#include <thread>
#include <unordered_map>
#include <vector>

#include "gpuabi/abi.h"
#include "gpuabi/platform.h"
#include "gpuabi/runtime.h"

namespace gpuabi {

// Device-side ring buffer header (matches host-side layout)
struct alignas(64) DeviceRingHeader {
    uint32_t head;
    uint32_t tail;
    uint32_t doorbell;
    uint32_t padding[13];  // Pad to 64 bytes
};

// Persistent kernel that runs on device
// Note: HIP uses __global__ just like CUDA
__global__ void persistent_runtime_kernel(DeviceRingHeader* h2d_ring, void* h2d_entries,
                                          size_t h2d_entry_size, size_t h2d_capacity,
                                          DeviceRingHeader* d2h_ring, void* d2h_entries,
                                          size_t d2h_entry_size, size_t d2h_capacity,
                                          volatile uint32_t* shutdown_flag) {
    // Only thread 0 processes commands (single-threaded for now)
    // Note: AMD wavefront is 64 threads, but we still use thread 0
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    while (!*shutdown_flag) {
        // Check for new commands
        uint32_t head = h2d_ring->head;
        uint32_t tail = h2d_ring->tail;

        if (head != tail) {
            // Process command at tail
            uint8_t* entry = static_cast<uint8_t*>(h2d_entries) + (tail * h2d_entry_size);
            uint32_t cmd_type = *reinterpret_cast<uint32_t*>(entry);

            // Handle command based on type
            switch (static_cast<CommandType>(cmd_type)) {
                case CommandType::ENQUEUE_REQUEST: {
                    // TODO: Implement request processing
                    break;
                }
                case CommandType::CANCEL_REQUEST: {
                    // TODO: Implement cancellation
                    break;
                }
                case CommandType::SHUTDOWN: {
                    *shutdown_flag = 1;
                    break;
                }
                default:
                    break;
            }

            // Advance tail with memory fence
            __threadfence();
            h2d_ring->tail = (tail + 1) % h2d_capacity;
        }

        // Yield - HIP doesn't have __nanosleep, use busy wait or s_sleep
        // s_sleep is AMD-specific intrinsic
        for (volatile int i = 0; i < 1000; i++) {
        }
    }
}

class HipRuntime : public Runtime {
public:
    HipRuntime()
        : running_(false),
          shutdown_flag_(nullptr),
          h2d_ring_(nullptr),
          h2d_entries_(nullptr),
          d2h_ring_(nullptr),
          d2h_entries_(nullptr) {}

    ~HipRuntime() override {
        stop();
        cleanup();
    }

    Status initialize(const RuntimeConfig& config) override {
        config_ = config;

        // Set device
        if (hipSetDevice(config.device_id) != hipSuccess) {
            return Status::INVALID_MODEL;
        }

        // Allocate shutdown flag (managed memory)
        if (hipMallocManaged(&shutdown_flag_, sizeof(uint32_t)) != hipSuccess) {
            return Status::OUT_OF_MEMORY;
        }
        *shutdown_flag_ = 0;

        // Allocate H2D ring buffer
        size_t h2d_size = sizeof(DeviceRingHeader) + (config.h2d_queue_size * sizeof(RequestDesc));
        if (hipMallocManaged(&h2d_ring_, h2d_size) != hipSuccess) {
            cleanup();
            return Status::OUT_OF_MEMORY;
        }
        h2d_ring_->head = 0;
        h2d_ring_->tail = 0;
        h2d_ring_->doorbell = 0;
        h2d_entries_ = reinterpret_cast<uint8_t*>(h2d_ring_) + sizeof(DeviceRingHeader);
        h2d_capacity_ = config.h2d_queue_size;

        // Allocate D2H ring buffer
        size_t d2h_size =
            sizeof(DeviceRingHeader) + (config.d2h_queue_size * sizeof(StreamingCompletionDesc));
        if (hipMallocManaged(&d2h_ring_, d2h_size) != hipSuccess) {
            cleanup();
            return Status::OUT_OF_MEMORY;
        }
        d2h_ring_->head = 0;
        d2h_ring_->tail = 0;
        d2h_ring_->doorbell = 0;
        d2h_entries_ = reinterpret_cast<uint8_t*>(d2h_ring_) + sizeof(DeviceRingHeader);
        d2h_capacity_ = config.d2h_queue_size;

        // Create stream for kernel launch
        if (hipStreamCreate(&kernel_stream_) != hipSuccess) {
            cleanup();
            return Status::INTERNAL_ERROR;
        }

        return Status::OK;
    }

    Status start() override {
        if (running_) {
            return Status::INVALID_STATE;
        }

        *shutdown_flag_ = 0;

        // Launch persistent kernel
        // Note: Using 64 threads per block (one wavefront) for AMD
        hipLaunchKernelGGL(persistent_runtime_kernel, dim3(1), dim3(64), 0, kernel_stream_,
                           h2d_ring_, h2d_entries_, sizeof(RequestDesc), h2d_capacity_, d2h_ring_,
                           d2h_entries_, sizeof(StreamingCompletionDesc), d2h_capacity_,
                           shutdown_flag_);

        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return Status::INTERNAL_ERROR;
        }

        running_ = true;

        // Start host-side polling thread
        host_thread_ = std::thread(&HipRuntime::host_loop, this);

        return Status::OK;
    }

    Status stop() override {
        if (!running_) {
            return Status::OK;
        }

        // Signal shutdown
        *shutdown_flag_ = 1;

        // Wait for kernel to finish
        hipStreamSynchronize(kernel_stream_);

        running_ = false;

        // Stop host thread
        if (host_thread_.joinable()) {
            host_thread_.join();
        }

        return Status::OK;
    }

    Status enqueue_request(const RequestDesc& request, uint64_t* request_id) override {
        std::lock_guard<std::mutex> lock(queue_mutex_);

        // Check if queue is full
        uint32_t head = h2d_ring_->head;
        uint32_t next_head = (head + 1) % h2d_capacity_;
        if (next_head == h2d_ring_->tail) {
            return Status::QUEUE_FULL;
        }

        // Assign request ID
        uint64_t id = next_request_id_++;
        RequestDesc* entry = reinterpret_cast<RequestDesc*>(static_cast<uint8_t*>(h2d_entries_) +
                                                            (head * sizeof(RequestDesc)));

        *entry = request;
        entry->request_id = id;

        active_requests_[id] = request;

        __sync_synchronize();
        h2d_ring_->head = next_head;
        h2d_ring_->doorbell++;

        if (request_id) {
            *request_id = id;
        }

        return Status::OK;
    }

    Status cancel_request(uint64_t request_id) override {
        std::lock_guard<std::mutex> lock(queue_mutex_);

        uint32_t head = h2d_ring_->head;
        uint32_t next_head = (head + 1) % h2d_capacity_;
        if (next_head == h2d_ring_->tail) {
            return Status::QUEUE_FULL;
        }

        struct CancelCmd {
            uint32_t cmd_type;
            uint64_t request_id;
        };

        CancelCmd* entry = reinterpret_cast<CancelCmd*>(static_cast<uint8_t*>(h2d_entries_) +
                                                        (head * sizeof(RequestDesc)));
        entry->cmd_type = static_cast<uint32_t>(CommandType::CANCEL_REQUEST);
        entry->request_id = request_id;

        __sync_synchronize();
        h2d_ring_->head = next_head;

        return Status::OK;
    }

    Status poll_completion(CompletionDesc* completion, bool* has_completion) override {
        std::lock_guard<std::mutex> lock(completion_mutex_);

        if (completions_.empty()) {
            *has_completion = false;
            return Status::OK;
        }

        *completion = completions_.front();
        completions_.pop();
        *has_completion = true;

        return Status::OK;
    }

    Status poll_streaming(StreamingCompletionDesc* streaming, bool* has_token) override {
        std::lock_guard<std::mutex> lock(streaming_mutex_);

        if (streaming_tokens_.empty()) {
            *has_token = false;
            return Status::OK;
        }

        *streaming = streaming_tokens_.front();
        streaming_tokens_.pop();
        *has_token = true;

        return Status::OK;
    }

    const RuntimeConfig& get_config() const override { return config_; }

    RuntimeStats get_stats() const override {
        RuntimeStats stats = {};
        stats.requests_processed = requests_processed_.load();
        stats.tokens_generated = tokens_generated_.load();
        return stats;
    }

private:
    void cleanup() {
        if (kernel_stream_) {
            hipStreamDestroy(kernel_stream_);
            kernel_stream_ = nullptr;
        }
        if (h2d_ring_) {
            hipFree(h2d_ring_);
            h2d_ring_ = nullptr;
        }
        if (d2h_ring_) {
            hipFree(d2h_ring_);
            d2h_ring_ = nullptr;
        }
        if (shutdown_flag_) {
            hipFree(shutdown_flag_);
            shutdown_flag_ = nullptr;
        }
    }

    void host_loop() {
        while (running_) {
            uint32_t head = d2h_ring_->head;
            uint32_t tail = d2h_ring_->tail;

            while (head != tail) {
                StreamingCompletionDesc* entry = reinterpret_cast<StreamingCompletionDesc*>(
                    static_cast<uint8_t*>(d2h_entries_) + (tail * sizeof(StreamingCompletionDesc)));

                {
                    std::lock_guard<std::mutex> lock(streaming_mutex_);
                    streaming_tokens_.push(*entry);
                }

                if (entry->flags & STREAM_FLAG_FINAL) {
                    CompletionDesc comp = {};
                    comp.request_id = entry->request_id;
                    comp.status = entry->status;
                    comp.tokens_generated = entry->token_index;

                    {
                        std::lock_guard<std::mutex> lock(completion_mutex_);
                        completions_.push(comp);
                    }

                    requests_processed_++;
                }

                tokens_generated_++;

                tail = (tail + 1) % d2h_capacity_;
                __sync_synchronize();
                d2h_ring_->tail = tail;
            }

            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }

    RuntimeConfig config_;
    std::atomic<bool> running_;
    std::thread host_thread_;

    volatile uint32_t* shutdown_flag_;
    DeviceRingHeader* h2d_ring_;
    void* h2d_entries_;
    size_t h2d_capacity_;
    DeviceRingHeader* d2h_ring_;
    void* d2h_entries_;
    size_t d2h_capacity_;
    hipStream_t kernel_stream_ = nullptr;

    std::mutex queue_mutex_;
    std::unordered_map<uint64_t, RequestDesc> active_requests_;
    uint64_t next_request_id_ = 1;

    std::mutex completion_mutex_;
    std::queue<CompletionDesc> completions_;

    std::mutex streaming_mutex_;
    std::queue<StreamingCompletionDesc> streaming_tokens_;

    std::atomic<uint64_t> requests_processed_{0};
    std::atomic<uint64_t> tokens_generated_{0};
};

std::unique_ptr<Runtime> create_runtime() { return std::make_unique<HipRuntime>(); }

}  // namespace gpuabi
