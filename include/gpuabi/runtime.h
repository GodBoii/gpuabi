#pragma once

#include <memory>
#include <string>

#include "gpuabi/abi.h"

namespace gpuabi {

// Forward declarations
class KernelRegistry;
class MemoryPool;
class Scheduler;

struct RuntimeConfig {
    uint16_t abi_major = ABI_MAJOR;
    uint16_t abi_minor = ABI_MINOR;
    size_t h2d_queue_size = 1024;
    size_t d2h_queue_size = 4096;
    size_t max_models = 4;
    size_t max_requests = 256;
    size_t max_batch_size = 64;
    size_t max_seq_len = 4096;
    size_t kv_cache_pages = 1024;
    size_t kv_cache_size_bytes = 0;  // 0 = auto
    int device_id = 0;
};

struct RuntimeStats {
    uint64_t requests_processed = 0;
    uint64_t tokens_generated = 0;
    uint64_t active_requests = 0;
    uint64_t kv_pages_used = 0;
    double avg_prefill_latency_ms = 0.0;
    double avg_decode_latency_ms = 0.0;
};

class Runtime {
public:
    virtual ~Runtime() = default;

    // Lifecycle
    virtual Status initialize(const RuntimeConfig& config) = 0;
    virtual Status start() = 0;
    virtual Status stop() = 0;

    // High-level request API
    virtual Status enqueue_request(const RequestDesc& request, uint64_t* request_id) = 0;
    virtual Status cancel_request(uint64_t request_id) = 0;

    // Completion polling
    virtual Status poll_completion(CompletionDesc* completion, bool* has_completion) = 0;
    virtual Status poll_streaming(StreamingCompletionDesc* streaming, bool* has_token) = 0;

    // Query
    virtual const RuntimeConfig& get_config() const = 0;
    virtual RuntimeStats get_stats() const = 0;

    // Low-level command interface (for advanced use)
    virtual Status submit_command(const void* cmd, size_t size) {
        (void)cmd;
        (void)size;
        return Status::UNSUPPORTED_FEATURE;
    }

    virtual bool poll_raw_completion(void* out, size_t max_size, size_t* actual_size) {
        (void)out;
        (void)max_size;
        (void)actual_size;
        return false;
    }

protected:
    Runtime() = default;
};

// Factory function
std::unique_ptr<Runtime> create_runtime();

}  // namespace gpuabi
