#include <cuda_runtime.h>

#include <atomic>
#include <mutex>
#include <queue>
#include <thread>
#include <unordered_map>
#include <vector>

#include "gpuabi/abi.h"
#include "gpuabi/kernel.h"
#include "gpuabi/memory.h"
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
__global__ void persistent_runtime_kernel(DeviceRingHeader* h2d_ring, void* h2d_entries,
                                          size_t h2d_entry_size, size_t h2d_capacity,
                                          DeviceRingHeader* d2h_ring, void* d2h_entries,
                                          size_t d2h_entry_size, size_t d2h_capacity,
                                          volatile uint32_t* shutdown_flag) {
    // Only thread 0 processes commands (single-threaded for now)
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
                    // For now, just acknowledge receipt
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

            // Advance tail
            __threadfence();
            h2d_ring->tail = (tail + 1) % h2d_capacity;
        }

        // Yield to avoid spinning too hard
        __nanosleep(1000);  // 1 microsecond
    }
}

class CudaRuntime : public Runtime {
public:
    CudaRuntime()
        : running_(false),
          shutdown_flag_(nullptr),
          h2d_ring_(nullptr),
          h2d_entries_(nullptr),
          d2h_ring_(nullptr),
          d2h_entries_(nullptr) {}

    ~CudaRuntime() override {
        stop();
        cleanup();
    }

    Status initialize(const RuntimeConfig& config) override {
        config_ = config;

        // Set device
        if (cudaSetDevice(config.device_id) != cudaSuccess) {
            return Status::INVALID_MODEL;  // Using as "invalid device"
        }

        // Allocate shutdown flag (managed memory for easy access)
        if (cudaMallocManaged(&shutdown_flag_, sizeof(uint32_t)) != cudaSuccess) {
            return Status::OUT_OF_MEMORY;
        }
        *shutdown_flag_ = 0;

        // Allocate H2D ring buffer
        size_t h2d_size = sizeof(DeviceRingHeader) + (config.h2d_queue_size * sizeof(RequestDesc));
        if (cudaMallocManaged(&h2d_ring_, h2d_size) != cudaSuccess) {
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
        if (cudaMallocManaged(&d2h_ring_, d2h_size) != cudaSuccess) {
            cleanup();
            return Status::OUT_OF_MEMORY;
        }
        d2h_ring_->head = 0;
        d2h_ring_->tail = 0;
        d2h_ring_->doorbell = 0;
        d2h_entries_ = reinterpret_cast<uint8_t*>(d2h_ring_) + sizeof(DeviceRingHeader);
        d2h_capacity_ = config.d2h_queue_size;

        // Create stream for kernel launch
        if (cudaStreamCreate(&kernel_stream_) != cudaSuccess) {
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
        persistent_runtime_kernel<<<1, 32, 0, kernel_stream_>>>(
            h2d_ring_, h2d_entries_, sizeof(RequestDesc), h2d_capacity_, d2h_ring_, d2h_entries_,
            sizeof(StreamingCompletionDesc), d2h_capacity_, shutdown_flag_);

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            return Status::INTERNAL_ERROR;
        }

        running_ = true;

        // Start host-side polling thread
        host_thread_ = std::thread(&CudaRuntime::host_loop, this);

        return Status::OK;
    }

    Status stop() override {
        if (!running_) {
            return Status::OK;
        }

        // Signal shutdown
        *shutdown_flag_ = 1;

        // Wait for kernel to finish
        cudaStreamSynchronize(kernel_stream_);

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

        // Copy request with assigned ID
        *entry = request;
        entry->request_id = id;

        // Track request
        active_requests_[id] = request;

        // Update head (with fence)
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

        // Check if queue is full
        uint32_t head = h2d_ring_->head;
        uint32_t next_head = (head + 1) % h2d_capacity_;
        if (next_head == h2d_ring_->tail) {
            return Status::QUEUE_FULL;
        }

        // Create cancel command
        struct CancelCmd {
            uint32_t cmd_type;
            uint64_t request_id;
        };

        CancelCmd* entry = reinterpret_cast<CancelCmd*>(static_cast<uint8_t*>(h2d_entries_) +
                                                        (head * sizeof(RequestDesc)));
        entry->cmd_type = static_cast<uint32_t>(CommandType::CANCEL_REQUEST);
        entry->request_id = request_id;

        // Update head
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
            cudaStreamDestroy(kernel_stream_);
            kernel_stream_ = nullptr;
        }
        if (h2d_ring_) {
            cudaFree(h2d_ring_);
            h2d_ring_ = nullptr;
        }
        if (d2h_ring_) {
            cudaFree(d2h_ring_);
            d2h_ring_ = nullptr;
        }
        if (shutdown_flag_) {
            cudaFree(shutdown_flag_);
            shutdown_flag_ = nullptr;
        }
    }

    void host_loop() {
        while (running_) {
            // Poll D2H ring for completions
            uint32_t head = d2h_ring_->head;
            uint32_t tail = d2h_ring_->tail;

            while (head != tail) {
                StreamingCompletionDesc* entry = reinterpret_cast<StreamingCompletionDesc*>(
                    static_cast<uint8_t*>(d2h_entries_) + (tail * sizeof(StreamingCompletionDesc)));

                // Process completion
                {
                    std::lock_guard<std::mutex> lock(streaming_mutex_);
                    streaming_tokens_.push(*entry);
                }

                // Check if this is a final completion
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

                // Advance tail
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

    // Device memory
    volatile uint32_t* shutdown_flag_;
    DeviceRingHeader* h2d_ring_;
    void* h2d_entries_;
    size_t h2d_capacity_;
    DeviceRingHeader* d2h_ring_;
    void* d2h_entries_;
    size_t d2h_capacity_;
    cudaStream_t kernel_stream_ = nullptr;

    // Host state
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

std::unique_ptr<Runtime> create_runtime() { return std::make_unique<CudaRuntime>(); }

}  // namespace gpuabi
