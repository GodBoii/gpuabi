#pragma once

#include <cstdint>
#include <cstddef>

namespace gpuabi {

// ABI version
constexpr uint16_t ABI_MAJOR = 1;
constexpr uint16_t ABI_MINOR = 0;
constexpr uint32_t ABI_MAGIC = 0x47504142; // 'GPAB'

// Command types
enum class CommandType : uint32_t {
    // Core commands
    ENQUEUE_REQUEST   = 0x01,
    CANCEL_REQUEST    = 0x02,
    UPDATE_POLICY     = 0x03,
    SHUTDOWN          = 0x04,
    HEARTBEAT         = 0x05,

    // Memory commands
    ALLOC_BUFFER      = 0x10,
    FREE_BUFFER       = 0x11,

    // Model commands (requires CAP_HOT_RELOAD)
    LOAD_MODEL        = 0x20,
    UNLOAD_MODEL      = 0x21,
    RELOAD_PLAN       = 0x22,

    // Query commands
    QUERY_SHAPE_CLASSES = 0x30,
};

// Completion types
enum class CompletionType : uint32_t {
    REQUEST           = 0x01,
    STREAM            = 0x02,
    ALLOC_BUFFER      = 0x10,
    LOAD_MODEL        = 0x20,
    UNLOAD_MODEL      = 0x21,
    HEARTBEAT         = 0x05,
    SHAPE_CLASSES     = 0x30,
};

// Status codes
enum class Status : uint32_t {
    OK                  = 0,
    QUEUE_FULL          = 1,
    INVALID_REQUEST     = 2,
    UNSUPPORTED_SHAPE   = 3,
    OUT_OF_MEMORY       = 4,
    OOM                 = 4,  // Alias for OUT_OF_MEMORY
    CANCELLED           = 5,
    INTERNAL_ERROR      = 6,
    INVALID_STATE       = 7,
    MODEL_NOT_READY     = 8,
    INVALID_MODEL       = 9,
    INVALID_PLAN        = 10,
    INVALID_BUFFER      = 11,
    UNSUPPORTED_FEATURE = 12,
    LIMIT_EXCEEDED      = 13,
    INVALID_SPEC        = 14,
    MODEL_EXISTS        = 15,
    INVALID_SIZE        = 16,
    INVALID_TYPE        = 17,
};

// Stream status codes
enum class StreamStatus : uint32_t {
    TOKEN        = 0,
    COMPLETE     = 1,
    ERROR        = 2,
    CANCELLED    = 3,
    BACKPRESSURE = 4,
};

// Capability bits
namespace Capability {
    constexpr uint32_t STREAMING        = 1 << 0;
    constexpr uint32_t LOGPROBS         = 1 << 1;
    constexpr uint32_t STOP_SEQUENCES   = 1 << 2;
    constexpr uint32_t QUANT_INT8       = 1 << 8;
    constexpr uint32_t QUANT_INT4       = 1 << 9;
    constexpr uint32_t QUANT_FP8        = 1 << 10;
    constexpr uint32_t TENSOR_PARALLEL  = 1 << 12;
    constexpr uint32_t PIPELINE_PARALLEL = 1 << 13;
    constexpr uint32_t SPECULATIVE      = 1 << 16;
    constexpr uint32_t HOT_RELOAD       = 1 << 17;
    constexpr uint32_t ZERO_COPY        = 1 << 18;
    constexpr uint32_t PREFIX_CACHING   = 1 << 19;
}

// Request flags
namespace RequestFlag {
    constexpr uint32_t STREAMING = 1 << 0;
    constexpr uint32_t LOGPROBS  = 1 << 1;
}

// Stream flags
namespace StreamFlag {
    constexpr uint32_t FINAL       = 1 << 0;
    constexpr uint32_t HAS_LOGPROB = 1 << 1;
    constexpr uint32_t EOS         = 1 << 2;
    constexpr uint32_t STOP        = 1 << 3;
}

// Limits array indices
namespace Limit {
    constexpr size_t MAX_H2D_QUEUE_SIZE   = 0;
    constexpr size_t MAX_D2H_QUEUE_SIZE   = 1;
    constexpr size_t MAX_MODELS           = 2;
    constexpr size_t MAX_REQUESTS         = 3;
    constexpr size_t MAX_SHAPE_CLASSES    = 4;
    constexpr size_t MAX_KV_PAGES         = 5;
    constexpr size_t MAX_BATCH_SIZE       = 6;
    constexpr size_t MAX_SEQ_LEN          = 7;
}

#pragma pack(push, 1)

struct AbiHeader {
    uint32_t magic;        // 4 bytes
    uint16_t major;        // 2 bytes
    uint16_t minor;        // 2 bytes
    uint32_t caps;         // 4 bytes
    uint32_t limits[8];    // 32 bytes
    uint32_t reserved[5];  // 20 bytes for alignment to 64 bytes
};
static_assert(sizeof(AbiHeader) == 64, "AbiHeader must be 64 bytes");

struct CompletionHeader {
    uint32_t completion_type;
    uint32_t size;
};

struct RequestDesc {
    uint64_t request_id;
    uint32_t model_id;
    uint32_t plan_id;
    uint32_t input_len;
    uint32_t max_new_tokens;
    uint32_t shape_class_id;
    uint32_t flags;
    uint32_t sampling_flags;
    float temperature;
    float top_p;
    uint32_t top_k;
    uint32_t stream_buffer_size;
    uint64_t input_tokens_handle;
    uint64_t output_tokens_handle;
    uint64_t output_logprobs_handle;
};

struct CompletionDesc {
    uint64_t request_id;
    uint32_t status;
    uint32_t tokens_generated;
    uint64_t output_tokens_handle;
    uint64_t output_logprobs_handle;
};

struct StreamingCompletionDesc {
    uint64_t request_id;
    uint32_t status;
    uint32_t token_index;
    uint32_t token_id;
    float logprob;
    uint32_t flags;
    uint32_t reserved;
};

#pragma pack(pop)

// Convenience constants for direct access (compatibility)
constexpr uint32_t REQUEST_FLAG_STREAMING = RequestFlag::STREAMING;
constexpr uint32_t REQUEST_FLAG_LOGPROBS  = RequestFlag::LOGPROBS;

constexpr uint32_t STREAM_FLAG_FINAL      = StreamFlag::FINAL;
constexpr uint32_t STREAM_FLAG_HAS_LOGPROB = StreamFlag::HAS_LOGPROB;
constexpr uint32_t STREAM_FLAG_EOS        = StreamFlag::EOS;
constexpr uint32_t STREAM_FLAG_STOP       = StreamFlag::STOP;

constexpr uint32_t STREAM_STATUS_STREAMING   = static_cast<uint32_t>(StreamStatus::TOKEN);
constexpr uint32_t STREAM_STATUS_COMPLETE    = static_cast<uint32_t>(StreamStatus::COMPLETE);
constexpr uint32_t STREAM_STATUS_ERROR       = static_cast<uint32_t>(StreamStatus::ERROR);
constexpr uint32_t STREAM_STATUS_CANCELLED   = static_cast<uint32_t>(StreamStatus::CANCELLED);
constexpr uint32_t STREAM_STATUS_BACKPRESSURE = static_cast<uint32_t>(StreamStatus::BACKPRESSURE);

// Buffer handle type
using BufferHandle = uint64_t;

// Memory command structures
struct AllocBufferCmd {
    uint32_t cmd_type;
    uint32_t buffer_type;
    uint64_t size;
    uint32_t flags;
    uint32_t reserved;
};

struct FreeBufferCmd {
    uint32_t cmd_type;
    uint64_t handle;
};

struct AllocBufferCompletion {
    uint64_t handle;
    uint32_t status;
    uint32_t reserved;
};

} // namespace gpuabi
