# Architecture

This document defines the system architecture, component interactions, and design decisions for gpuabi.

> **Implementation Status**: Phase 1 (MVP Loop) is complete. All core components are implemented with full CUDA and ROCm kernel support. See [roadmap.md](roadmap.md) for details.

## Design Principles

1. **GPU-Resident**: The runtime loop runs persistently on the GPU, minimizing CPU-GPU synchronization
2. **Stable ABI**: Binary-compatible interface that allows independent updates of host and device code
3. **Vendor-Agnostic**: Abstractions that work across NVIDIA (CUDA) and AMD (ROCm)
4. **Streaming-First**: Token-by-token output as a core feature
5. **Continuous Batching**: Dynamic request scheduling for maximum throughput

## System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         Host Process                             │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐  │
│  │   Client    │  │  Scheduler  │  │    Model Adapter        │  │
│  │  Requests   │──│  (Batching) │──│  (Weights, Tokenizer)   │  │
│  └─────────────┘  └──────┬──────┘  └─────────────────────────┘  │
│                          │                                       │
│  ┌───────────────────────┴───────────────────────────────────┐  │
│  │                    Host Runtime                            │  │
│  │  ┌─────────────┐              ┌─────────────────────────┐  │  │
│  │  │ H2D Ring    │──── Push ───▶│  Command Queue          │  │  │
│  │  │ (Commands)  │              │  (Device-visible)       │  │  │
│  │  └─────────────┘              └─────────────────────────┘  │  │
│  │  ┌─────────────┐              ┌─────────────────────────┐  │  │
│  │  │ D2H Ring    │◀─── Pull ────│  Completion Queue       │  │  │
│  │  │ (Results)   │              │  (Device-visible)       │  │  │
│  │  └─────────────┘              └─────────────────────────┘  │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                    ┌─────────┴─────────┐
                    │   PCIe / NVLink   │
                    └─────────┬─────────┘
                              │
┌─────────────────────────────────────────────────────────────────┐
│                           GPU                                    │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │                  Persistent Runtime Kernel                 │  │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────┐    │  │
│  │  │  Command    │  │   Kernel    │  │   Completion    │    │  │
│  │  │  Dispatch   │──│  Execution  │──│   Emission      │    │  │
│  │  └─────────────┘  └──────┬──────┘  └─────────────────┘    │  │
│  │                          │                                 │  │
│  │  ┌───────────────────────┴───────────────────────────┐    │  │
│  │  │                  Kernel Library                    │    │  │
│  │  │  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐  │    │  │
│  │  │  │ Embed   │ │  Attn   │ │   MLP   │ │ Sample  │  │    │  │
│  │  │  └─────────┘ └─────────┘ └─────────┘ └─────────┘  │    │  │
│  │  └───────────────────────────────────────────────────┘    │  │
│  └───────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │                     Device Memory                          │  │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────┐    │  │
│  │  │   Weights   │  │  KV Cache   │  │  Activations    │    │  │
│  │  │   (Static)  │  │  (Paged)    │  │  (Per-batch)    │    │  │
│  │  └─────────────┘  └─────────────┘  └─────────────────┘    │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## Components

### 1. Host API

The host API receives requests from clients and manages the request lifecycle:

- Receives requests with input tokens and sampling parameters
- Packages inputs into ABI request descriptors
- Manages request state (pending, running, complete)
- Delivers streaming tokens and final completions

**Key Interface** (`include/gpuabi/runtime.h`):
```cpp
class Runtime {
    Status enqueue_request(const RequestDesc& request, uint64_t* id);
    Status cancel_request(uint64_t request_id);
    Status poll_completion(CompletionDesc* completion, bool* has);
    Status poll_streaming(StreamingCompletionDesc* token, bool* has);
};
```

### 2. ABI Queues

Lock-free ring buffers for host-device communication:

- **H2D Ring**: Host-to-device command queue for enqueue and control
- **D2H Ring**: Device-to-host completion queue for results and streaming
- **Control Block**: Versioning, capabilities, and resource limits

**Ring Buffer Layout**:
```
┌─────────────────────────────────────────────┐
│ Header (64 bytes)                           │
│ ┌─────────┬─────────┬─────────┬──────────┐  │
│ │  Head   │  Tail   │Doorbell │ Padding  │  │
│ │ (4B)    │ (4B)    │ (4B)    │ (52B)    │  │
│ └─────────┴─────────┴─────────┴──────────┘  │
├─────────────────────────────────────────────┤
│ Entries (N × entry_size)                    │
│ ┌─────────────────────────────────────────┐ │
│ │ Entry 0: RequestDesc / Command          │ │
│ ├─────────────────────────────────────────┤ │
│ │ Entry 1: ...                            │ │
│ └─────────────────────────────────────────┘ │
└─────────────────────────────────────────────┘
```

### 3. GPU Runtime Loop

A persistent device-side kernel that owns token-step scheduling:

- Polls H2D ring for new commands
- Builds and executes work items for prefill and decode
- Manages KV cache allocation, residency, and eviction
- Dispatches kernels via a device-resident function table
- Emits completions to D2H ring

**Persistent Kernel Structure**:
```cpp
__global__ void persistent_runtime_kernel(
    DeviceRingHeader* h2d_ring,
    void* h2d_entries,
    DeviceRingHeader* d2h_ring,
    void* d2h_entries,
    volatile uint32_t* shutdown_flag
) {
    while (!*shutdown_flag) {
        // Poll for commands
        // Dispatch kernels
        // Emit completions
    }
}
```

### 4. Kernel Pack

A set of device kernels registered against a stable kernel ABI:

- Provides fast-path implementations for attention, MLP, norms, and sampling
- Kernels are indexed by stable `KernelId` values
- Supports multiple dtypes (FP16, BF16, INT8)

**Kernel Registry**:
```cpp
enum class KernelId : uint32_t {
    EMBED_FP16 = 100,
    RMSNORM_FP16 = 200,
    ATTN_PREFILL_FP16 = 300,
    ATTN_DECODE_FP16 = 310,
    MLP_SWIGLU_FP16 = 400,
    LM_HEAD_FP16 = 500,
    SAMPLE_GREEDY = 602,
};
```

### 5. Model Adapter Layer

Loads model checkpoints and provides model-specific configuration:

- Loads checkpoints (safetensors, PyTorch) and maps weight layouts
- Emits a `ModelSpec` with architecture parameters
- Provides shape classes and execution plans
- Handles tokenization on the host side

**Adapter Interface**:
```cpp
class ModelAdapter {
    virtual Status load(const std::string& path) = 0;
    virtual const ModelSpec& get_spec() const = 0;
    virtual std::vector<ShapeClass> get_shape_classes() const = 0;
    virtual const ExecutionPlan* get_plan(uint32_t shape_class_id) const = 0;
};
```

### 6. Scheduler

Continuous batching scheduler for maximum GPU utilization:

- Manages request state machine (pending → prefill → decode → complete)
- Builds batches with prefill/decode separation
- Allocates and frees KV cache pages per request
- Respects token budgets and batch size limits

**Scheduling Algorithm**:
```
1. Prioritize decode requests (latency-sensitive)
2. Fill remaining capacity with prefill requests
3. Respect token budgets:
   - max_prefill_tokens (e.g., 8192)
   - max_decode_batch (e.g., 256)
4. Allocate KV pages before prefill
5. Free KV pages after completion
```

## Data Flow

### Request Lifecycle

```
1. Submit Request
   ├── Host: Create RequestContext
   ├── Host: Add to pending queue
   └── Host: Assign request ID

2. Prefill Phase
   ├── Scheduler: Select for batch
   ├── Scheduler: Allocate KV pages
   ├── Runtime: Submit to H2D ring
   ├── GPU: Execute prefill kernels
   │   ├── Embedding lookup
   │   ├── For each layer:
   │   │   ├── RMSNorm (input)
   │   │   ├── Attention (full sequence)
   │   │   ├── RMSNorm (post-attn)
   │   │   └── MLP (SwiGLU)
   │   └── Final RMSNorm
   └── GPU: Write KV cache

3. Decode Phase (repeated per token)
   ├── Scheduler: Add to decode batch
   ├── Runtime: Submit decode command
   ├── GPU: Execute decode kernels
   │   ├── Embedding (single token)
   │   ├── For each layer:
   │   │   ├── RMSNorm
   │   │   ├── Attention (paged KV)
   │   │   ├── RMSNorm
   │   │   └── MLP
   │   ├── LM Head
   │   └── Sampling
   ├── GPU: Emit token to D2H ring
   └── Host: Stream to client

4. Completion
   ├── GPU: Emit final token (EOS or max)
   ├── Host: Mark request complete
   ├── Scheduler: Free KV pages
   └── Host: Return completion
```

## Memory Architecture

### Device Memory Layout

```
┌──────────────────────────────────────────────────────────────┐
│                      GPU Memory (e.g., 80GB)                  │
├──────────────────────────────────────────────────────────────┤
│  Model Weights (Static)                                       │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  Embeddings │ Layer 0 │ Layer 1 │ ... │ LM Head       │  │
│  │    (128MB)  │ (256MB) │ (256MB) │     │   (128MB)     │  │
│  └────────────────────────────────────────────────────────┘  │
│  Total: ~14GB for 7B model (FP16)                             │
├──────────────────────────────────────────────────────────────┤
│  KV Cache (Paged, Dynamic)                                    │
│  ┌──────┬──────┬──────┬──────┬──────┬──────┬──────┬──────┐  │
│  │Page 0│Page 1│Page 2│Page 3│ ...  │Page N│ Free │ Free │  │
│  └──────┴──────┴──────┴──────┴──────┴──────┴──────┴──────┘  │
│  Page size: 16 tokens × 32 layers × 32 heads × 128 dim × 2   │
│  Total: ~40GB for 4096 pages                                  │
├──────────────────────────────────────────────────────────────┤
│  Activations (Per-Batch)                                      │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  Hidden states │ Attention scores │ MLP intermediate   │  │
│  └────────────────────────────────────────────────────────┘  │
│  Total: ~2GB for batch_size=64, seq_len=4096                  │
├──────────────────────────────────────────────────────────────┤
│  Ring Buffers + Control                                       │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  H2D Ring (64KB) │ D2H Ring (256KB) │ Control (4KB)    │  │
│  └────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
```

### KV Page Structure

```
┌──────────────────────────────────────────────┐
│                   KV Page                     │
│  ┌────────────────────────────────────────┐  │
│  │  Layer 0: K [page_size × num_kv_heads × head_dim] │
│  │  Layer 0: V [page_size × num_kv_heads × head_dim] │
│  ├────────────────────────────────────────┤  │
│  │  Layer 1: K [...]                       │  │
│  │  Layer 1: V [...]                       │  │
│  ├────────────────────────────────────────┤  │
│  │  ... (32 layers for LLaMA-7B)          │  │
│  └────────────────────────────────────────┘  │
│  Size: 16 × 32 × 32 × 128 × 2 × 2 = 8MB    │
└──────────────────────────────────────────────┘
```

## Platform Abstraction

### CUDA vs ROCm Differences

| Concept | CUDA | ROCm/HIP |
|---------|------|----------|
| Thread group | Warp (32 threads) | Wavefront (64 threads) |
| Matrix ops | Tensor Cores (WMMA) | Matrix Cores (MFMA) |
| Shared memory | 48KB default | 64KB default |
| L2 cache | 40MB (A100) | 8MB (MI250X) |
| Memory bandwidth | 2TB/s (A100) | 3.2TB/s (MI250X) |

### Platform Macros

```cpp
#if defined(GPU_BACKEND_CUDA)
    #define GPU_DEVICE_FUNC __device__
    #define GPU_SYNCTHREADS() __syncthreads()
    #define GPU_THREADFENCE() __threadfence()
    #define THREADS_PER_GROUP 32
#elif defined(GPU_BACKEND_ROCM)
    #define GPU_DEVICE_FUNC __device__
    #define GPU_SYNCTHREADS() __syncthreads()
    #define GPU_THREADFENCE() __threadfence()
    #define THREADS_PER_GROUP 64
#endif
```

## Execution Plans

An execution plan maps operations to kernels for a shape class:

```cpp
struct ExecutionPlan {
    uint32_t plan_id;
    std::vector<PlanStage> stages;
};

struct PlanStage {
    PlanStageType stage_type;  // EMBED, ATTENTION, MLP, etc.
    KernelId kernel_id;        // Which kernel to dispatch
    uint32_t layer_idx;        // Layer index (if applicable)
    uint32_t flags;            // Stage-specific flags
};
```

**Example Plan (LLaMA-2 7B, 32 layers)**:
```
Stage   0: EMBED         → EMBED_FP16
Stage   1: NORM          → RMSNORM_FP16 (layer 0, input)
Stage   2: ATTN_PREFILL  → ATTN_PREFILL_FP16 (layer 0)
Stage   3: NORM          → RMSNORM_FP16 (layer 0, post-attn)
Stage   4: MLP           → MLP_SWIGLU_FP16 (layer 0)
... (repeat for layers 1-31)
Stage 129: NORM          → RMSNORM_FP16 (final)
Stage 130: LM_HEAD       → LM_HEAD_FP16
Stage 131: SAMPLE        → SAMPLE_GREEDY
```

## Thread Safety

| Component | Thread Safety | Mechanism |
|-----------|---------------|-----------|
| Runtime | Thread-safe | Mutex per operation |
| Scheduler | Thread-safe | Single mutex |
| Ring Buffers | Lock-free | SPSC, memory fences |
| KV Cache | Protected | Scheduler mutex |
| Kernel Registry | Immutable | Initialized once |

## Error Handling

Status codes propagate through all operations:

```cpp
enum class Status : uint32_t {
    OK = 0,
    QUEUE_FULL = 1,         // H2D ring at capacity
    INVALID_REQUEST = 2,    // Bad request parameters
    OUT_OF_MEMORY = 4,      // KV pages exhausted
    CANCELLED = 5,          // User cancelled
    INTERNAL_ERROR = 6,     // Runtime error
    // ...
};
```

## Extension Points

1. **Kernel Packs**: Additional kernels for new dtypes (INT4, FP8) or architectures
2. **Model Adapters**: New adapters for model families (Mistral, Qwen, Gemma)
3. **Schedulers**: Alternate batching policies (priority, fairness)
4. **Backends**: New GPU vendors (Intel, Apple)

## Performance Considerations

1. **Minimize PCIe Traffic**: Ring buffers batch commands/completions
2. **Avoid CPU-GPU Sync**: Persistent kernel eliminates launch overhead
3. **Memory Pooling**: Pre-allocated pages avoid allocation latency
4. **Continuous Batching**: Maximizes GPU occupancy
5. **Fused Kernels**: Reduce memory bandwidth (attention, MLP)
6. **Flash Attention**: O(1) memory for attention computation

See [kernel-guide.md](kernel-guide.md) for kernel optimization details.
