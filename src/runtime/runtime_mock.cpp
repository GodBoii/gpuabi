#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <queue>
#include <set>
#include <thread>
#include <unordered_map>

#include "gpuabi/abi.h"
#include "gpuabi/runtime.h"

namespace gpuabi {

// Mock runtime implementation for testing without GPU hardware

class MockRuntime : public Runtime {
public:
    MockRuntime() : running_(false), next_request_id_(1) {
        config_.abi_major = ABI_MAJOR;
        config_.abi_minor = ABI_MINOR;
        config_.max_batch_size = 32;
        config_.max_seq_len = 4096;
        config_.kv_cache_pages = 1024;
    }

    ~MockRuntime() override { stop(); }

    Status initialize(const RuntimeConfig& config) override {
        config_ = config;
        return Status::OK;
    }

    Status start() override {
        if (running_) {
            return Status::INVALID_STATE;
        }
        running_ = true;
        worker_thread_ = std::thread(&MockRuntime::worker_loop, this);
        return Status::OK;
    }

    Status stop() override {
        if (!running_) {
            return Status::OK;
        }
        running_ = false;
        if (worker_thread_.joinable()) {
            worker_thread_.join();
        }
        return Status::OK;
    }

    Status enqueue_request(const RequestDesc& request, uint64_t* request_id) override {
        std::lock_guard<std::mutex> lock(queue_mutex_);

        if (request.max_new_tokens == 0 || request.max_new_tokens > config_.max_seq_len) {
            return Status::INVALID_REQUEST;
        }

        MockRequest req;
        req.desc = request;
        req.id = next_request_id_++;
        req.tokens_generated = 0;
        req.max_tokens = request.max_new_tokens;

        pending_requests_.push(req);

        if (request_id) {
            *request_id = req.id;
        }

        return Status::OK;
    }

    Status cancel_request(uint64_t request_id) override {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        cancelled_requests_.insert(request_id);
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
    struct MockRequest {
        RequestDesc desc;
        uint64_t id;
        uint32_t tokens_generated;
        uint32_t max_tokens;
    };

    void emit_final_stream_entry(const MockRequest& req, StreamStatus status) {
        if (!(req.desc.flags & REQUEST_FLAG_STREAMING)) {
            return;
        }

        StreamingCompletionDesc final_token = {};
        final_token.request_id = req.id;
        final_token.status = static_cast<uint32_t>(status);
        final_token.token_index = req.tokens_generated;
        final_token.flags = STREAM_FLAG_FINAL;

        std::lock_guard<std::mutex> stream_lock(streaming_mutex_);
        streaming_tokens_.push(final_token);
    }

    void worker_loop() {
        while (running_) {
            process_requests();
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }

    void process_requests() {
        std::lock_guard<std::mutex> lock(queue_mutex_);

        if (pending_requests_.empty()) {
            return;
        }

        // Process one token per request per iteration (simulates batched decode)
        std::queue<MockRequest> still_pending;

        while (!pending_requests_.empty()) {
            MockRequest req = pending_requests_.front();
            pending_requests_.pop();

            // Check if cancelled
            if (cancelled_requests_.count(req.id)) {
                cancelled_requests_.erase(req.id);

                emit_final_stream_entry(req, StreamStatus::CANCELLED);

                // Emit cancellation completion
                CompletionDesc comp = {};
                comp.request_id = req.id;
                comp.status = static_cast<uint32_t>(Status::CANCELLED);

                std::lock_guard<std::mutex> comp_lock(completion_mutex_);
                completions_.push(comp);
                continue;
            }

            // Generate a mock token
            if (req.desc.flags & REQUEST_FLAG_STREAMING) {
                StreamingCompletionDesc token = {};
                token.request_id = req.id;
                token.status = STREAM_STATUS_STREAMING;
                token.token_index = req.tokens_generated;
                token.token_id = 1000 + req.tokens_generated;  // Mock token ID
                token.logprob = -0.5f;
                token.flags = STREAM_FLAG_HAS_LOGPROB;

                std::lock_guard<std::mutex> stream_lock(streaming_mutex_);
                streaming_tokens_.push(token);
            }

            req.tokens_generated++;
            tokens_generated_++;

            // Check if complete
            if (req.tokens_generated >= req.max_tokens) {
                // Emit final completion
                emit_final_stream_entry(req, StreamStatus::COMPLETE);

                CompletionDesc comp = {};
                comp.request_id = req.id;
                comp.status = static_cast<uint32_t>(Status::OK);
                comp.tokens_generated = req.tokens_generated;

                std::lock_guard<std::mutex> comp_lock(completion_mutex_);
                completions_.push(comp);
                requests_processed_++;
            } else {
                // Still in progress
                still_pending.push(req);
            }
        }

        pending_requests_ = std::move(still_pending);
    }

    RuntimeConfig config_;
    std::atomic<bool> running_;
    std::thread worker_thread_;

    std::mutex queue_mutex_;
    std::queue<MockRequest> pending_requests_;
    std::set<uint64_t> cancelled_requests_;
    uint64_t next_request_id_;

    std::mutex completion_mutex_;
    std::queue<CompletionDesc> completions_;

    std::mutex streaming_mutex_;
    std::queue<StreamingCompletionDesc> streaming_tokens_;

    std::atomic<uint64_t> requests_processed_{0};
    std::atomic<uint64_t> tokens_generated_{0};
};

std::unique_ptr<Runtime> create_runtime() { return std::make_unique<MockRuntime>(); }

}  // namespace gpuabi
