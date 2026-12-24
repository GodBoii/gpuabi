# API Reference

This document provides a comprehensive reference for all public APIs in gpuabi.

## Table of Contents

- [ABI Layer (abi.h)](#abi-layer)
- [Runtime (runtime.h)](#runtime)
- [Memory Management (memory.h)](#memory-management)
- [Kernel Registry (kernel.h)](#kernel-registry)
- [Scheduler (scheduler.h)](#scheduler)
- [Model Adapters (adapter.h)](#model-adapters)
- [Platform Abstraction (platform.h)](#platform-abstraction)

---

## ABI Layer

**Header**: `gpuabi/abi.h`

The ABI layer defines the binary interface between host and device, including command/completion structures and capability negotiation.

### Version Constants

```cpp
namespace gpuabi {
    constexpr uint16_t ABI_MAJOR = 1;     // Major version
    constexpr uint16_t ABI_MINOR = 0;     // Minor version
    constexpr uint32_t ABI_MAGIC = 0x47504142;  // 'GPAB'
}
```

### Command Types

```cpp
enum class CommandType : uint32_t {
    // Core commands
    ENQUEUE_REQUEST   = 0x01,  // Submit inference request
    CANCEL_REQUEST    = 0x02,  // Cancel running request
    UPDATE_POLICY     = 0x03,  // Update scheduling policy
    SHUTDOWN          = 0x04,  // Graceful shutdown
    HEARTBEAT         = 0x05,  // Health check

    // Memory commands
    ALLOC_BUFFER      = 0x10,  // Allocate device buffer
    FREE_BUFFER       = 0x11,  // Free device buffer

    // Model commands (requires CAP_HOT_RELOAD)
    LOAD_MODEL        = 0x20,  // Load new model
    UNLOAD_MODEL      = 0x21,  // Unload model
    RELOAD_PLAN       = 0x22,  // Reload execution plan

    // Query commands
    QUERY_SHAPE_CLASSES = 0x30,  // Get available shape classes
};
```

### Status Codes

```cpp
enum class Status : uint32_t {
    OK                  = 0,   // Success
    QUEUE_FULL          = 1,   // Ring buffer full
    INVALID_REQUEST     = 2,   // Malformed request
    UNSUPPORTED_SHAPE   = 3,   // Shape class not available
    OUT_OF_MEMORY       = 4,   // Device OOM
    CANCELLED           = 5,   // Request was cancelled
    INTERNAL_ERROR      = 6,   // Internal failure
    INVALID_STATE       = 7,   // Wrong state for operation
    MODEL_NOT_READY     = 8,   // Model still loading
    INVALID_MODEL       = 9,   // Unknown model ID
    INVALID_PLAN        = 10,  // Unknown plan ID
    INVALID_BUFFER      = 11,  // Bad buffer handle
    UNSUPPORTED_FEATURE = 12,  // Capability not available
    LIMIT_EXCEEDED      = 13,  // Limit overflow
    INVALID_SPEC        = 14,  // Bad model spec
    MODEL_EXISTS        = 15,  // Duplicate model ID
    INVALID_SIZE        = 16,  // Size mismatch
    INVALID_TYPE        = 17,  // Type mismatch
};
```

### Capability Bits

```cpp
namespace Capability {
    constexpr uint32_t STREAMING         = 1 << 0;   // Token streaming
    constexpr uint32_t LOGPROBS          = 1 << 1;   // Log probabilities
    constexpr uint32_t STOP_SEQUENCES    = 1 << 2;   // Stop sequence detection
    constexpr uint32_t QUANT_INT8        = 1 << 8;   // INT8 quantization
    constexpr uint32_t QUANT_INT4        = 1 << 9;   // INT4 quantization
    constexpr uint32_t QUANT_FP8         = 1 << 10;  // FP8 quantization
    constexpr uint32_t TENSOR_PARALLEL   = 1 << 12;  // Multi-GPU TP
    constexpr uint32_t PIPELINE_PARALLEL = 1 << 13;  // Pipeline parallelism
    constexpr uint32_t SPECULATIVE       = 1 << 16;  // Speculative decoding
    constexpr uint32_t HOT_RELOAD        = 1 << 17;  // Runtime model loading
    constexpr uint32_t ZERO_COPY         = 1 << 18;  // Zero-copy inputs
    constexpr uint32_t PREFIX_CACHING    = 1 << 19;  // Prefix cache
}
```

### Limits Array Indices

```cpp
namespace Limit {
    constexpr size_t MAX_H2D_QUEUE_SIZE   = 0;  // Host-to-device queue
    constexpr size_t MAX_D2H_QUEUE_SIZE   = 1;  // Device-to-host queue
    constexpr size_t MAX_MODELS           = 2;  // Concurrent models
    constexpr size_t MAX_REQUESTS         = 3;  // In-flight requests
    constexpr size_t MAX_SHAPE_CLASSES    = 4;  // Shape classes per model
    constexpr size_t MAX_KV_PAGES         = 5;  // KV cache pages
    constexpr size_t MAX_BATCH_SIZE       = 6;  // Batch size
    constexpr size_t MAX_SEQ_LEN          = 7;  // Sequence length
}
```

### Core Structures

#### AbiHeader

64-byte header for capability negotiation.

```cpp
struct AbiHeader {
    uint32_t magic;        // Must be ABI_MAGIC
    uint16_t major;        // ABI major version
    uint16_t minor;        // ABI minor version
    uint32_t caps;         // Capability bits (OR of Capability::*)
    uint32_t limits[8];    // Runtime limits (indexed by Limit::*)
    uint32_t reserved[5];  // Reserved for future use
};
static_assert(sizeof(AbiHeader) == 64);
```

#### RequestDesc

Describes an inference request.

```cpp
struct RequestDesc {
    uint64_t request_id;           // Caller-provided request ID
    uint32_t model_id;             // Target model
    uint32_t plan_id;              // Execution plan
    uint32_t input_len;            // Number of input tokens
    uint32_t max_new_tokens;       // Maximum tokens to generate
    uint32_t shape_class_id;       // Shape class constraint
    uint32_t flags;                // RequestFlag::*
    uint32_t sampling_flags;       // Sampling options
    float temperature;             // Sampling temperature
    float top_p;                   // Nucleus sampling threshold
    uint32_t top_k;                // Top-k sampling
    uint32_t stream_buffer_size;   // Streaming buffer depth
    uint64_t input_tokens_handle;  // Buffer with input tokens
    uint64_t output_tokens_handle; // Buffer for output tokens
    uint64_t output_logprobs_handle; // Buffer for logprobs (optional)
};
```

The CPU mock accepts a positive `max_new_tokens` no greater than
`RuntimeConfig::max_seq_len`. Outside that range, `enqueue_request` returns
`Status::INVALID_REQUEST` without assigning a request ID or queueing work.

#### CompletionDesc

Final completion status for a request.

```cpp
struct CompletionDesc {
    uint64_t request_id;           // Request that completed
    uint32_t status;               // Status code
    uint32_t tokens_generated;     // Number of tokens produced
    uint64_t output_tokens_handle; // Buffer containing tokens
    uint64_t output_logprobs_handle; // Buffer containing logprobs
};
```

#### StreamingCompletionDesc

Per-token streaming output.

```cpp
struct StreamingCompletionDesc {
    uint64_t request_id;    // Parent request
    uint32_t status;        // StreamStatus::*
    uint32_t token_index;   // Position in sequence
    uint32_t token_id;      // Generated token
    float logprob;          // Token log probability
    uint32_t flags;         // StreamFlag::*
    uint32_t reserved;
};
```

### Request Flags

```cpp
namespace RequestFlag {
    constexpr uint32_t STREAMING = 1 << 0;  // Enable token streaming
    constexpr uint32_t LOGPROBS  = 1 << 1;  // Request log probabilities
}
```

### Stream Flags

```cpp
namespace StreamFlag {
    constexpr uint32_t FINAL       = 1 << 0;  // Last token in sequence
    constexpr uint32_t HAS_LOGPROB = 1 << 1;  // logprob field is valid
    constexpr uint32_t EOS         = 1 << 2;  // End-of-sequence token
    constexpr uint32_t STOP        = 1 << 3;  // Stop sequence matched
}
```

---

## Runtime

**Header**: `gpuabi/runtime.h`

The Runtime class provides the primary interface for submitting requests and receiving completions.

### RuntimeConfig

Configuration for runtime initialization.

```cpp
struct RuntimeConfig {
    uint16_t abi_major = ABI_MAJOR;     // Required ABI major version
    uint16_t abi_minor = ABI_MINOR;     // Required ABI minor version
    size_t h2d_queue_size = 1024;       // Command queue capacity
    size_t d2h_queue_size = 4096;       // Completion queue capacity
    size_t max_models = 4;              // Maximum concurrent models
    size_t max_requests = 256;          // Maximum in-flight requests
    size_t max_batch_size = 64;         // Maximum batch size
    size_t max_seq_len = 4096;          // Maximum sequence length
    size_t kv_cache_pages = 1024;       // KV cache pages
    size_t kv_cache_size_bytes = 0;     // KV cache size (0 = auto)
    int device_id = 0;                  // Target GPU device
};
```

### RuntimeStats

Runtime performance statistics.

```cpp
struct RuntimeStats {
    uint64_t requests_processed = 0;     // Total completed requests
    uint64_t tokens_generated = 0;       // Total tokens generated
    uint64_t active_requests = 0;        // Currently running requests
    uint64_t kv_pages_used = 0;          // KV cache pages in use
    double avg_prefill_latency_ms = 0.0; // Average prefill time
    double avg_decode_latency_ms = 0.0;  // Average decode time per token
};
```

### Runtime Class

```cpp
class Runtime {
public:
    virtual ~Runtime() = default;

    // Lifecycle management
    virtual Status initialize(const RuntimeConfig& config) = 0;
    virtual Status start() = 0;
    virtual Status stop() = 0;

    // Request handling
    virtual Status enqueue_request(const RequestDesc& request,
                                   uint64_t* request_id) = 0;
    virtual Status cancel_request(uint64_t request_id) = 0;

    // Completion polling
    virtual Status poll_completion(CompletionDesc* completion,
                                   bool* has_completion) = 0;
    virtual Status poll_streaming(StreamingCompletionDesc* streaming,
                                  bool* has_token) = 0;

    // Query
    virtual const RuntimeConfig& get_config() const = 0;
    virtual RuntimeStats get_stats() const = 0;

    // Advanced: raw command interface
    virtual Status submit_command(const void* cmd, size_t size);
    virtual bool poll_raw_completion(void* out, size_t max_size,
                                     size_t* actual_size);
};

// Factory function
std::unique_ptr<Runtime> create_runtime();
```

### Usage Example

```cpp
#include "gpuabi/runtime.h"

using namespace gpuabi;

// Create and configure runtime
auto runtime = create_runtime();

RuntimeConfig config;
config.max_batch_size = 32;
config.max_seq_len = 4096;
config.kv_cache_pages = 2048;

runtime->initialize(config);
runtime->start();

// Submit a request
RequestDesc request = {};
request.model_id = 0;
request.max_new_tokens = 100;
request.flags = RequestFlag::STREAMING;
request.temperature = 0.7f;
request.top_p = 0.9f;

uint64_t request_id;
runtime->enqueue_request(request, &request_id);

// Poll for streaming tokens
while (true) {
    StreamingCompletionDesc token;
    bool has_token;
    runtime->poll_streaming(&token, &has_token);

    if (has_token) {
        process_token(token.token_id);
        if (token.flags & StreamFlag::FINAL) break;
    }
}

runtime->stop();
```

---

## Memory Management

**Header**: `gpuabi/memory.h`

Memory management interfaces for device buffers and KV cache.

### Buffer Types

```cpp
enum class BufferType : uint32_t {
    INPUT   = 1,  // Input token buffer
    OUTPUT  = 2,  // Output token buffer
    LOGPROB = 3,  // Log probability buffer
    STAGING = 4,  // Host-device staging
};
```

### Handle Type Constants

```cpp
constexpr uint64_t HANDLE_TYPE_MASK    = 0xF000000000000000ULL;
constexpr uint64_t HANDLE_TYPE_INPUT   = 0x1000000000000000ULL;
constexpr uint64_t HANDLE_TYPE_OUTPUT  = 0x2000000000000000ULL;
constexpr uint64_t HANDLE_TYPE_LOGPROB = 0x3000000000000000ULL;
constexpr uint64_t HANDLE_TYPE_STAGING = 0x4000000000000000ULL;
```

### MemoryPool Class

```cpp
class MemoryPool {
public:
    virtual ~MemoryPool() = default;

    // Allocation
    virtual Status allocate(size_t size, BufferHandle* handle) = 0;
    virtual Status free(BufferHandle handle) = 0;

    // Access
    virtual void* get_pointer(BufferHandle handle) const = 0;
    virtual size_t get_size(BufferHandle handle) const = 0;

    // Statistics
    virtual size_t get_total_size() const = 0;
    virtual size_t get_allocated_size() const = 0;
    virtual size_t get_free_size() const = 0;
};

// Factory
std::unique_ptr<MemoryPool> create_memory_pool(size_t size);
```

### KVCacheConfig

```cpp
struct KVCacheConfig {
    uint32_t page_size = 16;    // Tokens per page
    uint32_t max_pages = 1024;  // Maximum pages
    uint32_t num_layers = 32;   // Transformer layers
    uint32_t num_heads = 32;    // Attention heads
    uint32_t head_dim = 128;    // Dimension per head
};
```

### KVCache Class

```cpp
class KVCache {
public:
    virtual ~KVCache() = default;

    // Page allocation
    virtual Status allocate_page(uint32_t* page_id) = 0;
    virtual Status free_page(uint32_t page_id) = 0;

    // Access
    virtual void* get_page_pointer(uint32_t page_id) const = 0;

    // Query
    virtual const KVCacheConfig& get_config() const = 0;
    virtual size_t get_total_pages() const = 0;
    virtual size_t get_free_pages() const = 0;
};

// Factory
std::unique_ptr<KVCache> create_kv_cache(const KVCacheConfig& config);
```

---

## Kernel Registry

**Header**: `gpuabi/kernel.h`

Registry for GPU kernels with stable IDs across backends.

### Kernel IDs

```cpp
enum class KernelId : uint32_t {
    // Embedding
    EMBED_FP16 = 100,
    EMBED_BF16 = 101,

    // Normalization
    RMSNORM_FP16 = 200,
    RMSNORM_BF16 = 201,
    LAYERNORM_FP16 = 210,
    LAYERNORM_BF16 = 211,

    // Attention
    ATTN_PREFILL_FP16 = 300,
    ATTN_PREFILL_BF16 = 301,
    ATTN_DECODE_FP16 = 310,
    ATTN_DECODE_BF16 = 311,

    // MLP
    MLP_SWIGLU_FP16 = 400,
    MLP_SWIGLU_BF16 = 401,
    MLP_GELU_FP16 = 410,
    MLP_GELU_BF16 = 411,

    // LM Head
    LM_HEAD_FP16 = 500,
    LM_HEAD_BF16 = 501,

    // Sampling
    SAMPLE_TOPK = 600,
    SAMPLE_TOPP = 601,
    SAMPLE_GREEDY = 602,
};
```

### KernelDesc

```cpp
struct KernelDesc {
    uint32_t kernel_id;       // KernelId enum value
    uint16_t abi_major;       // ABI version
    uint16_t abi_minor;
    uint32_t flags;           // Kernel flags
    uint32_t num_args;        // Number of kernel arguments
    uint32_t workspace_bytes; // Scratch space requirement
    uint32_t launch_type;     // LaunchType enum
    uint32_t dtype_mask;      // Supported data types
};
```

### KernelLaunchParams

```cpp
struct KernelLaunchParams {
    uint32_t grid_x, grid_y, grid_z;    // Grid dimensions
    uint32_t block_x, block_y, block_z; // Block dimensions
    uint32_t shared_mem_bytes;          // Shared memory
    void* stream;                        // GPU stream
};
```

### KernelRegistry Class

```cpp
using KernelFunc = void(*)(void** args, const KernelLaunchParams* params);

class KernelRegistry {
public:
    virtual ~KernelRegistry() = default;

    virtual bool register_kernel(KernelId id, const KernelDesc& desc,
                                 KernelFunc func) = 0;
    virtual const KernelDesc* get_kernel(KernelId id) const = 0;
    virtual KernelFunc get_kernel_func(KernelId id) const = 0;
    virtual size_t get_kernel_count() const = 0;
};

// Factory (backend-specific)
std::unique_ptr<KernelRegistry> create_kernel_registry();
```

---

## Scheduler

**Header**: `gpuabi/scheduler.h`

Continuous batching scheduler for request management.

### RequestState

```cpp
enum class RequestState : uint32_t {
    PENDING = 0,     // Waiting in queue
    PREFILLING = 1,  // Running prefill
    DECODING = 2,    // Running decode
    COMPLETED = 3,   // Finished successfully
    CANCELLED = 4,   // User cancelled
    FAILED = 5,      // Error occurred
};
```

### RequestContext

```cpp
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
    std::vector<uint32_t> kv_page_ids;
    uint32_t kv_position;

    // Sampling
    float temperature;
    float top_p;
    uint32_t top_k;

    // Streaming
    bool streaming_enabled;
    uint32_t tokens_streamed;

    // Timing (nanoseconds)
    uint64_t submit_time_ns;
    uint64_t start_time_ns;
    uint64_t first_token_time_ns;
    uint64_t complete_time_ns;
};
```

### Batch

```cpp
struct Batch {
    std::vector<RequestContext*> prefill_requests;
    std::vector<RequestContext*> decode_requests;

    uint32_t total_prefill_tokens;
    uint32_t total_decode_tokens;
    uint32_t max_seq_len;

    bool is_empty() const;
    size_t size() const;
};
```

### SchedulerConfig

```cpp
struct SchedulerConfig {
    // Batching limits
    uint32_t max_batch_size = 64;
    uint32_t max_prefill_batch = 8;
    uint32_t max_prefill_tokens = 8192;
    uint32_t max_decode_batch = 256;

    // Memory
    uint32_t max_kv_pages = 4096;
    uint32_t kv_page_size = 16;

    // Policy
    bool enable_chunked_prefill = true;
    uint32_t prefill_chunk_size = 512;
    bool preemption_enabled = false;

    // Timeouts
    uint64_t request_timeout_ms = 60000;
};
```

### Scheduler Class

```cpp
class Scheduler {
public:
    explicit Scheduler(const SchedulerConfig& config);
    ~Scheduler();

    // Request management
    Status add_request(const RequestDesc& desc,
                       const std::vector<uint32_t>& tokens,
                       uint64_t* request_id);
    Status cancel_request(uint64_t request_id);
    Status get_request_state(uint64_t request_id,
                             RequestState* state) const;

    // Batch scheduling
    Batch schedule_batch();
    void complete_batch(const Batch& batch,
                        const std::vector<uint32_t>& new_tokens);

    // KV cache management
    Status allocate_kv_pages(RequestContext* request, uint32_t num_pages);
    void free_kv_pages(RequestContext* request);

    // Streaming output
    bool has_streaming_tokens() const;
    std::vector<StreamingCompletionDesc> get_streaming_tokens();

    // Completions
    bool has_completions() const;
    std::vector<CompletionDesc> get_completions();

    // Statistics
    struct Stats {
        uint64_t requests_pending;
        uint64_t requests_running;
        uint64_t requests_completed;
        uint64_t kv_pages_used;
        uint64_t kv_pages_free;
    };
    Stats get_stats() const;
};
```

---

## Model Adapters

**Header**: `gpuabi/adapter.h`

Model-specific configuration and weight loading.

### Model Enumerations

```cpp
enum class ModelType : uint32_t {
    DECODER_ONLY = 0,
    ENCODER_DECODER = 1,
};

enum class ActivationType : uint32_t {
    GELU = 0,
    SILU = 1,   // SwiGLU
    RELU = 2,
};

enum class NormType : uint32_t {
    LAYER_NORM = 0,
    RMS_NORM = 1,
};

enum class PositionEmbedType : uint32_t {
    ABSOLUTE = 0,
    ROTARY = 1,   // RoPE
    ALIBI = 2,
};

enum class AttentionType : uint32_t {
    MULTI_HEAD = 0,
    GROUPED_QUERY = 1,  // GQA
    MULTI_QUERY = 2,    // MQA
};
```

### ModelSpec

```cpp
struct ModelSpec {
    // Identity
    char model_family[64];      // e.g., "llama"
    char model_variant[64];     // e.g., "7b"
    uint32_t model_version;

    // Architecture
    ModelType model_type;
    uint32_t num_layers;
    uint32_t hidden_dim;
    uint32_t intermediate_dim;
    uint32_t num_attention_heads;
    uint32_t num_kv_heads;       // For GQA/MQA
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t max_seq_len;

    // Components
    ActivationType activation;
    NormType norm_type;
    PositionEmbedType position_embed;
    AttentionType attention_type;

    // Precision
    uint32_t dtype_mask;

    // Memory
    uint32_t kv_page_size;
    float eps;

    // RoPE
    float rope_theta;
    float rope_scaling_factor;
};
```

### ShapeClass

```cpp
struct ShapeClass {
    uint32_t shape_class_id;
    uint32_t min_seq_len;
    uint32_t max_seq_len;
    uint32_t min_batch_size;
    uint32_t max_batch_size;
    uint32_t plan_id;
};
```

### ExecutionPlan

```cpp
enum class PlanStageType : uint32_t {
    EMBED = 0,
    ATTENTION_PREFILL = 1,
    ATTENTION_DECODE = 2,
    MLP = 3,
    NORM = 4,
    LM_HEAD = 5,
    SAMPLE = 6,
};

struct PlanStage {
    PlanStageType stage_type;
    KernelId kernel_id;
    uint32_t layer_idx;
    uint32_t flags;
};

struct ExecutionPlan {
    uint32_t plan_id;
    uint32_t num_stages;
    std::vector<PlanStage> stages;
};
```

### Weight Handles

```cpp
struct WeightHandle {
    BufferHandle buffer;
    size_t offset;
    size_t size;
    uint32_t dtype;
};

struct LayerWeights {
    WeightHandle q_proj, k_proj, v_proj, o_proj;  // Attention
    WeightHandle gate_proj, up_proj, down_proj;   // MLP
    WeightHandle input_norm, post_attn_norm;      // Norms
};

struct ModelWeights {
    WeightHandle token_embed;
    WeightHandle position_embed;
    std::vector<LayerWeights> layers;
    WeightHandle output_norm;
    WeightHandle lm_head;
};
```

### ModelAdapter Class

```cpp
class ModelAdapter {
public:
    virtual ~ModelAdapter() = default;

    // Loading
    virtual Status load(const std::string& path) = 0;

    // Model info
    virtual const ModelSpec& get_spec() const = 0;
    virtual std::vector<ShapeClass> get_shape_classes() const = 0;
    virtual const ExecutionPlan* get_plan(uint32_t shape_class_id) const = 0;
    virtual const ModelWeights& get_weights() const = 0;

    // Tokenization
    virtual Status tokenize(const std::string& text,
                            std::vector<uint32_t>* tokens) const = 0;
    virtual Status detokenize(const std::vector<uint32_t>& tokens,
                              std::string* text) const = 0;

    // Special tokens
    virtual uint32_t get_bos_token_id() const = 0;
    virtual uint32_t get_eos_token_id() const = 0;
    virtual uint32_t get_pad_token_id() const = 0;
};
```

### AdapterRegistry

```cpp
using AdapterFactory = std::function<std::unique_ptr<ModelAdapter>()>;

class AdapterRegistry {
public:
    static AdapterRegistry& instance();

    void register_adapter(const std::string& model_family,
                          AdapterFactory factory);
    std::unique_ptr<ModelAdapter> create_adapter(
        const std::string& model_family) const;
    std::vector<std::string> list_adapters() const;
};

// Registration macro
#define REGISTER_ADAPTER(family, AdapterClass) \
    static bool _registered_##AdapterClass = []() { \
        AdapterRegistry::instance().register_adapter(family, []() { \
            return std::make_unique<AdapterClass>(); \
        }); \
        return true; \
    }()
```

---

## Platform Abstraction

**Header**: `gpuabi/platform.h`

Vendor-agnostic GPU operations.

### Platform Macros

```cpp
// CUDA backend
#if defined(GPU_BACKEND_CUDA)
    #define GPU_DEVICE_FUNC __device__
    #define GPU_HOST_FUNC __host__
    #define GPU_GLOBAL_FUNC __global__
    #define GPU_SHARED __shared__
    #define GPU_SYNCTHREADS() __syncthreads()
    #define GPU_THREADFENCE() __threadfence()
    #define THREADS_PER_GROUP 32   // Warp size

// ROCm backend
#elif defined(GPU_BACKEND_ROCM)
    #define GPU_DEVICE_FUNC __device__
    #define GPU_HOST_FUNC __host__
    #define GPU_GLOBAL_FUNC __global__
    #define GPU_SHARED __shared__
    #define GPU_SYNCTHREADS() __syncthreads()
    #define GPU_THREADFENCE() __threadfence()
    #define THREADS_PER_GROUP 64   // Wavefront size

// Mock backend
#else
    #define GPU_DEVICE_FUNC
    #define GPU_HOST_FUNC
    #define GPU_GLOBAL_FUNC
    #define GPU_SHARED
    #define GPU_SYNCTHREADS()
    #define GPU_THREADFENCE()
    #define THREADS_PER_GROUP 32
#endif
```

### GpuError

```cpp
enum class GpuError {
    SUCCESS = 0,
    OUT_OF_MEMORY,
    INVALID_DEVICE,
    LAUNCH_FAILED,
    SYNC_FAILED,
    NOT_SUPPORTED,
};
```

### DeviceInfo

```cpp
struct DeviceInfo {
    int device_id;
    char name[256];
    size_t total_memory;
    int compute_capability_major;
    int compute_capability_minor;
    int multiprocessor_count;
    int max_threads_per_block;
    size_t shared_memory_per_block;
};
```

### Platform Functions

```cpp
namespace platform {

// Device management
GpuError get_device_count(int* count);
GpuError get_device_info(int device_id, DeviceInfo* info);
GpuError set_device(int device_id);
GpuError get_device(int* device_id);

// Memory allocation
GpuError malloc_device(void** ptr, size_t size);
GpuError free_device(void* ptr);
GpuError malloc_host(void** ptr, size_t size);
GpuError free_host(void* ptr);
GpuError malloc_managed(void** ptr, size_t size);

// Memory transfers
GpuError memcpy_h2d(void* dst, const void* src, size_t size);
GpuError memcpy_d2h(void* dst, const void* src, size_t size);
GpuError memcpy_d2d(void* dst, const void* src, size_t size);
GpuError memcpy_h2d_async(void* dst, const void* src, size_t size,
                          void* stream);
GpuError memcpy_d2h_async(void* dst, const void* src, size_t size,
                          void* stream);

// Stream management
GpuError stream_create(void** stream);
GpuError stream_destroy(void* stream);
GpuError stream_synchronize(void* stream);

// Event management
GpuError event_create(void** event);
GpuError event_destroy(void* event);
GpuError event_record(void* event, void* stream);
GpuError event_synchronize(void* event);
GpuError event_elapsed_time(float* ms, void* start, void* end);

// Synchronization
GpuError device_synchronize();
GpuError get_last_error();
const char* get_error_string(GpuError error);

}  // namespace platform
```

---

## Error Handling

All functions that can fail return a `Status` or `GpuError` enum. Check return values and handle errors appropriately:

```cpp
Status status = runtime->enqueue_request(request, &id);
if (status != Status::OK) {
    switch (status) {
        case Status::QUEUE_FULL:
            // Retry later
            break;
        case Status::OUT_OF_MEMORY:
            // Free resources or fail
            break;
        default:
            // Log and handle
            break;
    }
}
```

---

## Thread Safety

- **Runtime**: All methods are thread-safe. Multiple threads can enqueue requests and poll completions.
- **Scheduler**: Protected by internal mutex. Safe for concurrent access.
- **MemoryPool/KVCache**: Not thread-safe. Use external synchronization if accessed from multiple threads.
- **KernelRegistry**: Read-only after initialization. Thread-safe for lookups.

---

## See Also

- [Architecture Overview](architecture.md)
- [Getting Started](getting-started.md)
- [Kernel Implementation Guide](kernel-guide.md)
