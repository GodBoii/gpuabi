#pragma once

#include "gpuabi/abi.h"
#include "gpuabi/memory.h"
#include "gpuabi/adapter.h"
#include <cstdint>
#include <memory>
#include <vector>
#include <queue>
#include <unordered_map>
#include <mutex>

namespace gpuabi {

// ============================================================================
// Request State
// ============================================================================

enum class RequestState : uint32_t {
    PENDING = 0,          // Waiting in queue
    PREFILLING = 1,       // Running prefill
    DECODING = 2,         // Running decode
    COMPLETED = 3,        // Finished successfully
    CANCELLED = 4,        // User cancelled
    FAILED = 5,           // Error occurred
};

struct RequestContext {
    // Identity
    uint64_t request_id;
    uint32_t model_id;

    // State
    RequestState state;
    uint32_t shape_class_id;

    // Sequence
    std::vector<uint32_t> input_tokens;
    std::vector<uint32_t> output_tokens;
    uint32_t input_len;
    uint32_t output_len;
    uint32_t max_output_len;

    // KV cache
    std::vector<uint32_t> kv_page_ids;    // Pages allocated for this request
    uint32_t kv_position;                  // Current position in KV cache

    // Sampling
    float temperature;
    float top_p;
    uint32_t top_k;

    // Streaming
    bool streaming_enabled;
    uint32_t tokens_streamed;

    // Timing
    uint64_t submit_time_ns;
    uint64_t start_time_ns;
    uint64_t first_token_time_ns;
    uint64_t complete_time_ns;
};

// ============================================================================
// Batch
// ============================================================================

struct Batch {
    std::vector<RequestContext*> prefill_requests;  // New requests to prefill
    std::vector<RequestContext*> decode_requests;   // Existing requests to decode

    // Combined properties
    uint32_t total_prefill_tokens;
    uint32_t total_decode_tokens;
    uint32_t max_seq_len;

    bool is_empty() const {
        return prefill_requests.empty() && decode_requests.empty();
    }

    size_t size() const {
        return prefill_requests.size() + decode_requests.size();
    }
};

// ============================================================================
// Scheduler Configuration
// ============================================================================

struct SchedulerConfig {
    // Batching
    uint32_t max_batch_size = 64;
    uint32_t max_prefill_batch = 8;
    uint32_t max_prefill_tokens = 8192;
    uint32_t max_decode_batch = 256;

    // Memory
    uint32_t max_kv_pages = 4096;
    uint32_t kv_page_size = 16;

    // Scheduling policy
    bool enable_chunked_prefill = true;
    uint32_t prefill_chunk_size = 512;
    bool preemption_enabled = true;   // Enable LRU eviction

    // Eviction policy
    float eviction_threshold = 0.9f;  // Start eviction when usage > 90%
    uint32_t min_evict_pages = 16;    // Minimum pages to free per eviction

    // Timeouts
    uint64_t request_timeout_ms = 60000;
};

// ============================================================================
// Scheduler
// ============================================================================

class Scheduler {
public:
    explicit Scheduler(const SchedulerConfig& config);
    ~Scheduler();

    // Request management
    Status add_request(const RequestDesc& desc, const std::vector<uint32_t>& tokens,
                       uint64_t* request_id);
    Status cancel_request(uint64_t request_id);
    Status get_request_state(uint64_t request_id, RequestState* state) const;

    // Batch scheduling
    Batch schedule_batch();
    void complete_batch(const Batch& batch, const std::vector<uint32_t>& new_tokens);

    // KV cache management
    Status allocate_kv_pages(RequestContext* request, uint32_t num_pages);
    void free_kv_pages(RequestContext* request);

    // Streaming
    bool has_streaming_tokens() const;
    std::vector<StreamingCompletionDesc> get_streaming_tokens();

    // Completions
    bool has_completions() const;
    std::vector<CompletionDesc> get_completions();

    // Stats
    struct Stats {
        uint64_t requests_pending;
        uint64_t requests_running;
        uint64_t requests_completed;
        uint64_t requests_evicted;
        uint64_t kv_pages_used;
        uint64_t kv_pages_free;
    };
    Stats get_stats() const;

private:
    // Internal methods
    void advance_request(RequestContext* request, uint32_t new_token);
    void complete_request(RequestContext* request, Status status);
    uint32_t select_shape_class(const RequestContext* request) const;
    bool can_add_to_batch(const Batch& batch, const RequestContext* request) const;

    // LRU eviction
    void touch_request(RequestContext* request);  // Update access time
    uint32_t evict_lru_requests(uint32_t pages_needed);  // Evict to free pages
    RequestContext* find_lru_candidate() const;  // Find eviction candidate

    SchedulerConfig config_;

    // Request tracking
    mutable std::mutex mutex_;
    uint64_t next_request_id_ = 1;
    std::unordered_map<uint64_t, std::unique_ptr<RequestContext>> requests_;

    // Queues
    std::queue<uint64_t> pending_queue_;           // Requests waiting for prefill
    std::vector<uint64_t> running_requests_;       // Requests in decode phase

    // KV page management
    struct PageInfo {
        bool used = false;
        uint64_t owner_request_id = 0;  // Request that owns this page
        uint64_t last_access_ns = 0;    // Last access timestamp
    };
    std::vector<PageInfo> pages_;
    uint32_t pages_allocated_ = 0;

    // Request LRU tracking
    std::unordered_map<uint64_t, uint64_t> request_last_access_;  // request_id -> timestamp

    // Output queues
    std::queue<StreamingCompletionDesc> streaming_queue_;
    std::queue<CompletionDesc> completion_queue_;

    // Stats
    uint64_t requests_completed_ = 0;
    uint64_t requests_evicted_ = 0;
};

} // namespace gpuabi
