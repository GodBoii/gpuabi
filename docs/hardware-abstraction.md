# Hardware Abstraction Layer

This document defines the vendor-agnostic abstractions that enable the runtime to operate on both NVIDIA (CUDA) and AMD (ROCm) GPUs.

## Overview

The gpuabi runtime targets multiple GPU vendors without vendor-specific code paths in the core runtime logic. This is achieved through:
- Abstract primitive types
- Vendor-specific backend implementations
- Common memory model assumptions
- Separate kernel packs per vendor

## Vendor Differences Summary

| Aspect | NVIDIA (CUDA) | AMD (ROCm) |
|--------|---------------|------------|
| Thread group | Warp (32 threads) | Wavefront (64 threads) |
| Kernel binary | PTX → CUBIN | HIP → HSACO |
| Interconnect | NVLink | Infinity Fabric |
| Memory coherence | Different domains | Coherent with CPU |
| Compute unit | SM (Streaming Multiprocessor) | CU (Compute Unit) |

The runtime abstracts these differences; kernel implementations must account for them.

## Abstract Primitives

### Device

Represents a physical GPU.

```c
typedef struct GpuDevice GpuDevice;

// Operations
GpuDevice* gpu_device_create(int device_index);
void gpu_device_destroy(GpuDevice* device);
int gpu_device_get_compute_capability(GpuDevice* device);
size_t gpu_device_get_memory_size(GpuDevice* device);
```

| Vendor | Mapping |
|--------|---------|
| CUDA | CUdevice / cudaDeviceProp |
| ROCm | hipDevice_t / hipDeviceProp_t |

### Stream

Represents an ordered sequence of operations.

```c
typedef struct GpuStream GpuStream;

// Operations
GpuStream* gpu_stream_create(GpuDevice* device);
void gpu_stream_destroy(GpuStream* stream);
void gpu_stream_synchronize(GpuStream* stream);
```

| Vendor | Mapping |
|--------|---------|
| CUDA | CUstream / cudaStream_t |
| ROCm | hipStream_t |

### Event

Represents a synchronization point.

```c
typedef struct GpuEvent GpuEvent;

// Operations
GpuEvent* gpu_event_create(GpuDevice* device);
void gpu_event_destroy(GpuEvent* event);
void gpu_event_record(GpuEvent* event, GpuStream* stream);
void gpu_event_synchronize(GpuEvent* event);
float gpu_event_elapsed_ms(GpuEvent* start, GpuEvent* end);
```

| Vendor | Mapping |
|--------|---------|
| CUDA | CUevent / cudaEvent_t |
| ROCm | hipEvent_t |

### Memory

Memory allocation and transfer primitives.

```c
typedef struct GpuMemory GpuMemory;

// Device memory
GpuMemory* gpu_memory_alloc(GpuDevice* device, size_t size);
void gpu_memory_free(GpuMemory* mem);
void* gpu_memory_get_ptr(GpuMemory* mem);

// Host-pinned memory
void* gpu_host_alloc(size_t size);
void gpu_host_free(void* ptr);

// Transfers
void gpu_memcpy_h2d(GpuMemory* dst, void* src, size_t size, GpuStream* stream);
void gpu_memcpy_d2h(void* dst, GpuMemory* src, size_t size, GpuStream* stream);
void gpu_memcpy_d2d(GpuMemory* dst, GpuMemory* src, size_t size, GpuStream* stream);
```

| Vendor | Mapping |
|--------|---------|
| CUDA | cuMemAlloc / cudaMalloc, cuMemcpyAsync / cudaMemcpyAsync |
| ROCm | hipMalloc, hipMemcpyAsync |

## Atomic Operations

The lock-free ring queues require specific atomic operations:

### Required Atomics

| Operation | Description | CUDA | ROCm |
|-----------|-------------|------|------|
| atomic_load | Load with acquire semantics | atomicLoad | __atomic_load_n |
| atomic_store | Store with release semantics | atomicStore | __atomic_store_n |
| atomic_cas | Compare-and-swap | atomicCAS | atomicCAS |
| atomic_fetch_add | Fetch and add | atomicAdd | atomicAdd |

### Memory Ordering

The runtime assumes:
- **Acquire-release semantics** for queue head/tail updates
- **Relaxed ordering** allowed for counters and telemetry
- **Device-wide visibility** for control block updates

## Kernel Launch

### Launch Parameters

```c
struct KernelLaunchParams {
  uint32_t grid_x, grid_y, grid_z;     // Grid dimensions
  uint32_t block_x, block_y, block_z;  // Block dimensions
  uint32_t shared_mem_bytes;           // Dynamic shared memory
  GpuStream* stream;                   // Execution stream
};
```

### Launch Abstraction

```c
void gpu_kernel_launch(
  GpuKernel* kernel,
  KernelLaunchParams* params,
  void** args,
  size_t num_args
);
```

| Vendor | Mapping |
|--------|---------|
| CUDA | cuLaunchKernel / cudaLaunchKernel |
| ROCm | hipLaunchKernel / hipModuleLaunchKernel |

## Memory Model

### Coherence Assumptions

1. **Host-device coherence**: Host-pinned memory visible to device after explicit synchronization
2. **Device-global coherence**: Global memory writes visible to all threads after __threadfence()
3. **No implicit coherence**: Explicit synchronization required between host and device

### Visibility Requirements

| Producer | Consumer | Synchronization |
|----------|----------|-----------------|
| Host write | Device read | Stream synchronize or event |
| Device write | Host read | Stream synchronize or event |
| Device write | Device read (same stream) | Implicit ordering |
| Device write | Device read (different stream) | Event dependency |

## Persistent Kernel Requirements

The GPU runtime loop runs as a persistent kernel. Requirements:

### Grid Persistence

- Single thread block (or cooperative group) runs indefinitely
- Block must not terminate until SHUTDOWN command
- Watchdog timer prevents infinite hangs

### Resource Limits

| Resource | Minimum Requirement |
|----------|---------------------|
| Registers per thread | 128 |
| Shared memory per block | 48 KB |
| Threads per block | 256 |
| Blocks per SM | 1 (persistent) |

### Cooperative Groups (optional)

For multi-block persistent kernels:

| Vendor | API |
|--------|-----|
| CUDA | cudaLaunchCooperativeKernel |
| ROCm | hipLaunchCooperativeKernel |

## Target Hardware

### NVIDIA

| Generation | Compute Capability | Example GPUs |
|------------|-------------------|--------------|
| Ampere | sm_80, sm_86 | A100, A10, RTX 3090 |
| Hopper | sm_90 | H100, H200 |

Minimum: sm_80 (Ampere)

### AMD

| Architecture | GFX Version | Example GPUs |
|--------------|-------------|--------------|
| CDNA2 | gfx90a | MI250, MI250X |
| CDNA3 | gfx942 | MI300X, MI300A |

Minimum: gfx90a (CDNA2)

## Backend Selection

Backend is selected at build time:

```c
#if defined(GPU_BACKEND_CUDA)
  #include "backend_cuda.h"
#elif defined(GPU_BACKEND_ROCM)
  #include "backend_rocm.h"
#else
  #error "No GPU backend defined"
#endif
```

Runtime detection is not supported; the binary is vendor-specific.

## Kernel Packs

Kernel packs are vendor-specific binary bundles containing compiled kernels.

### Format

| Vendor | Source | Intermediate | Binary |
|--------|--------|--------------|--------|
| CUDA | CUDA C++ | PTX | CUBIN/fatbin |
| ROCm | HIP C++ | LLVM IR | HSACO |

### Kernel Pack Structure

```
kernel_pack_cuda.bin:
  - header (version, kernel count, capability)
  - kernel_0: attention_prefill_fp16 (sm_80, sm_90)
  - kernel_1: attention_decode_fp16 (sm_80, sm_90)
  - ...

kernel_pack_rocm.bin:
  - header (version, kernel count, gfx version)
  - kernel_0: attention_prefill_fp16 (gfx90a, gfx942)
  - kernel_1: attention_decode_fp16 (gfx90a, gfx942)
  - ...
```

### Kernel Registration

```c
// Kernel pack provides registration function
void register_kernels(KernelRegistry* registry) {
  registry->add(KERNEL_ATTN_PREFILL_FP16, &attn_prefill_fp16_desc);
  registry->add(KERNEL_ATTN_DECODE_FP16, &attn_decode_fp16_desc);
  // ...
}
```

Kernel IDs are stable across vendors; implementations differ.

## Thread Synchronization

### Warp/Wavefront Abstraction

```c
// Abstract thread group size
#if defined(GPU_BACKEND_CUDA)
  #define THREADS_PER_GROUP 32   // warp
#elif defined(GPU_BACKEND_ROCM)
  #define THREADS_PER_GROUP 64   // wavefront
#endif

// Vendor-agnostic primitives
uint32_t gpu_ballot(bool predicate);           // __ballot_sync / __ballot
int gpu_shuffle(int val, int src_lane);        // __shfl_sync / __shfl
bool gpu_any(bool predicate);                  // __any_sync / __any
bool gpu_all(bool predicate);                  // __all_sync / __all
```

### Block Synchronization

```c
void gpu_syncthreads();                        // __syncthreads (both)
void gpu_threadfence();                        // __threadfence (both)
void gpu_threadfence_block();                  // __threadfence_block (both)
void gpu_threadfence_system();                 // __threadfence_system (both)
```

| Primitive | CUDA | ROCm (HIP) |
|-----------|------|------------|
| gpu_syncthreads | __syncthreads() | __syncthreads() |
| gpu_threadfence | __threadfence() | __threadfence() |
| gpu_ballot | __ballot_sync(mask, pred) | __ballot(pred) |
| gpu_shuffle | __shfl_sync(mask, val, lane) | __shfl(val, lane) |

Note: CUDA requires explicit mask for warp-level primitives; HIP does not.

## Alignment Requirements

### Memory Alignment

| Type | CUDA | ROCm |
|------|------|------|
| Device global | 256 bytes | 256 bytes |
| Shared memory | 128 bytes | 128 bytes |
| Buffer handles | 16 bytes | 16 bytes |

### Structure Packing

All ABI structures use:
- Natural alignment for fields
- No padding between fields (explicit padding where needed)
- Little-endian byte order

## Error Handling

Backend errors are mapped to abstract error codes:

```c
typedef enum {
  GPU_SUCCESS = 0,
  GPU_ERROR_OUT_OF_MEMORY,
  GPU_ERROR_INVALID_DEVICE,
  GPU_ERROR_LAUNCH_FAILED,
  GPU_ERROR_SYNC_FAILED,
  GPU_ERROR_NOT_SUPPORTED,
} GpuError;
```

| CUDA Error | ROCm Error | Abstract Error |
|------------|------------|----------------|
| CUDA_ERROR_OUT_OF_MEMORY | hipErrorOutOfMemory | GPU_ERROR_OUT_OF_MEMORY |
| CUDA_ERROR_INVALID_DEVICE | hipErrorInvalidDevice | GPU_ERROR_INVALID_DEVICE |
| CUDA_ERROR_LAUNCH_FAILED | hipErrorLaunchFailure | GPU_ERROR_LAUNCH_FAILED |

## Host-Device Communication

The lock-free command rings require careful attention to memory visibility.

### Memory Mapping Modes

| Mode | CUDA | ROCm | Use Case |
|------|------|------|----------|
| Device-only | cudaMalloc | hipMalloc | Weights, KV cache |
| Host-pinned | cudaHostAlloc | hipHostMalloc | Staging buffers |
| Mapped | cudaHostAlloc(Mapped) | hipHostMalloc(hipHostMallocMapped) | Command rings |
| Managed | cudaMallocManaged | hipMallocManaged | Not used (perf) |

### Command Ring Implementation

The H2D and D2H rings use mapped memory for low-latency host-device communication:

```c
// Ring buffer in mapped memory
struct CommandRing {
  volatile uint32_t head;      // written by producer
  volatile uint32_t tail;      // written by consumer
  volatile uint32_t doorbell;  // notification counter
  uint8_t padding[52];         // align entries to 64 bytes
  RingEntry entries[];         // fixed-size entries
};
```

### Visibility Semantics

| Operation | CUDA Requirement | ROCm Requirement |
|-----------|------------------|------------------|
| Host writes entry | Write to mapped memory | Write to mapped memory |
| Host updates head | atomic_store + fence | atomic_store (coherent) |
| Device reads head | atomic_load | atomic_load |
| Device reads entry | No barrier needed | No barrier needed |

**Key difference**: ROCm on AMD GPUs with coherent memory (MI250/MI300) has CPU-GPU cache coherence. CUDA requires explicit fences for visibility.

### Doorbell Mechanism

```c
// Host side (after writing command)
void host_ring_doorbell(CommandRing* ring) {
  atomic_store(&ring->head, new_head, memory_order_release);
  atomic_fetch_add(&ring->doorbell, 1, memory_order_release);
}

// Device side (polling)
__device__ void device_poll_commands(CommandRing* ring) {
  uint32_t last_doorbell = 0;
  while (running) {
    uint32_t db = atomic_load(&ring->doorbell, memory_order_acquire);
    if (db != last_doorbell) {
      process_new_commands(ring);
      last_doorbell = db;
    }
    // Yield to avoid starving other work
    __nanosleep(100);
  }
}
```

## Multi-GPU Support

### Topology Discovery

```c
struct GpuTopology {
  uint32_t num_devices;
  GpuDevice* devices[];
  LinkType links[][MAX_GPUS];  // peer-to-peer link types
};

enum LinkType {
  LINK_NONE = 0,
  LINK_PCIE,
  LINK_NVLINK,          // NVIDIA only
  LINK_INFINITY_FABRIC, // AMD only
};
```

### Peer-to-Peer Access

```c
bool gpu_can_access_peer(GpuDevice* from, GpuDevice* to);
void gpu_enable_peer_access(GpuDevice* from, GpuDevice* to);
void gpu_memcpy_peer(GpuMemory* dst, GpuDevice* dst_dev,
                     GpuMemory* src, GpuDevice* src_dev,
                     size_t size, GpuStream* stream);
```

| Vendor | P2P API | High-speed Link |
|--------|---------|-----------------|
| CUDA | cudaDeviceCanAccessPeer | NVLink (900 GB/s on H100) |
| ROCm | hipDeviceCanAccessPeer | Infinity Fabric (800 GB/s on MI300X) |

### Tensor Parallel Considerations

For multi-GPU tensor parallelism:

| Operation | CUDA | ROCm |
|-----------|------|------|
| All-reduce | NCCL | RCCL |
| All-gather | NCCL | RCCL |
| Point-to-point | cudaMemcpyPeer | hipMemcpyPeer |

The runtime abstracts collective operations but requires vendor-specific libraries:
- NVIDIA: NCCL (NVIDIA Collective Communications Library)
- AMD: RCCL (ROCm Collective Communications Library)

## Persistent Kernel Details

### NVIDIA Implementation

```c
// Persistent kernel launched as cooperative kernel
cudaLaunchCooperativeKernel(
  runtime_loop_kernel,
  dim3(1),              // single block
  dim3(256),            // 256 threads
  args,
  shared_mem_bytes,
  stream
);

// Inside kernel: use grid-wide sync for multi-block
cooperative_groups::grid_group grid = cooperative_groups::this_grid();
grid.sync();
```

### AMD Implementation

```c
// Persistent kernel with HIP
hipLaunchCooperativeKernel(
  runtime_loop_kernel,
  dim3(1),
  dim3(256),
  args,
  shared_mem_bytes,
  stream
);

// Inside kernel: similar cooperative groups API
// Note: AMD wavefront is 64 threads, affects occupancy calculations
```

### Occupancy Differences

| Resource | NVIDIA (A100) | AMD (MI250) |
|----------|---------------|-------------|
| Max registers/thread | 255 | 256 |
| Max shared mem/block | 164 KB | 64 KB |
| Max threads/block | 1024 | 1024 |
| Threads per warp/wave | 32 | 64 |

Kernel implementations must balance register usage and occupancy per vendor.

## Math Library Abstraction

Device-side math functions with vendor mapping:

```c
// Floating-point operations
float gpu_expf(float x);      // expf / __expf
float gpu_logf(float x);      // logf / __logf
float gpu_sqrtf(float x);     // sqrtf / __sqrtf
float gpu_rsqrtf(float x);    // rsqrtf / __rsqrtf

// Half-precision (FP16)
__half gpu_hexp(__half x);    // hexp / __hexp
__half gpu_hlog(__half x);    // hlog / __hlog

// BFloat16
__nv_bfloat16 gpu_bf16_exp(__nv_bfloat16 x);  // vendor-specific
```

| Function | CUDA | ROCm |
|----------|------|------|
| Fast exp | __expf() | __expf() |
| Fast rsqrt | rsqrtf() | __frsqrt_rn() |
| FP16 mul-add | __hfma() | __hfma() |
| BF16 support | Native (Ampere+) | Native (CDNA2+) |

## Testing Vendor Compatibility

### Conformance Tests

Each vendor backend must pass:

1. **Memory tests**: Allocation, transfer, mapping
2. **Sync tests**: Atomics, fences, events
3. **Kernel tests**: Launch, cooperative groups
4. **Ring tests**: Command/completion round-trip
5. **Numeric tests**: Math function accuracy

### Performance Parity

Target: Within 10% throughput between vendors for equivalent hardware tiers:
- A100 (80GB) ↔ MI250X (128GB)
- H100 (80GB) ↔ MI300X (192GB)
