# Kernel Implementation Guide

This guide covers implementing GPU kernels for gpuabi, including CUDA and ROCm backends.

> **Status**: All Phase 1 kernels are implemented for both CUDA and ROCm. See [Implemented Kernels](#implemented-kernels) below.

## Overview

gpuabi uses a kernel registry pattern where kernels are identified by stable IDs that work across vendors. Each kernel has:

1. **Kernel ID**: Stable identifier (e.g., `KernelId::RMSNORM_FP16`)
2. **Parameter struct**: Packed struct containing all kernel arguments
3. **Device kernel**: The actual GPU code (`__global__` function)
4. **Launch wrapper**: Host function that sets up grid/block dimensions

## Kernel IDs

Kernels are grouped by category with reserved ID ranges:

```cpp
enum class KernelId : uint32_t {
    // Embedding (100-199)
    EMBED_FP16 = 100,
    EMBED_BF16 = 101,

    // Normalization (200-299)
    RMSNORM_FP16 = 200,
    RMSNORM_BF16 = 201,
    LAYERNORM_FP16 = 210,
    LAYERNORM_BF16 = 211,

    // Attention (300-399)
    ATTN_PREFILL_FP16 = 300,
    ATTN_PREFILL_BF16 = 301,
    ATTN_DECODE_FP16 = 310,
    ATTN_DECODE_BF16 = 311,

    // MLP (400-499)
    MLP_SWIGLU_FP16 = 400,
    MLP_SWIGLU_BF16 = 401,
    MLP_GELU_FP16 = 410,
    MLP_GELU_BF16 = 411,

    // LM Head (500-599)
    LM_HEAD_FP16 = 500,
    LM_HEAD_BF16 = 501,

    // Sampling (600-699)
    SAMPLE_TOPK = 600,
    SAMPLE_TOPP = 601,
    SAMPLE_GREEDY = 602,
};
```

When adding new kernels, choose IDs in the appropriate range to maintain organization.

## Implementation Pattern

### 1. Define Parameter Struct

Create a packed struct with all kernel inputs/outputs:

```cpp
struct RMSNormParams {
    const half* input;      // [batch_size, seq_len, hidden_dim]
    const half* weight;     // [hidden_dim]
    half* output;           // [batch_size, seq_len, hidden_dim]
    float eps;              // Normalization epsilon
    uint32_t batch_size;
    uint32_t seq_len;
    uint32_t hidden_dim;
};
```

Guidelines:
- Put pointers first for alignment
- Use explicit types (`uint32_t`, `float`, not `int`, `double`)
- Document tensor shapes in comments
- Keep structs as small as possible

### 2. Implement Device Kernel

Write the CUDA/HIP kernel:

```cpp
__global__ void rmsnorm_kernel_fp16(
    const half* input,
    const half* weight,
    half* output,
    float eps,
    uint32_t hidden_dim
) {
    // Each block handles one position (batch_idx * seq_len + seq_idx)
    uint32_t pos = blockIdx.x;
    uint32_t tid = threadIdx.x;

    // Declare shared memory for reduction
    extern __shared__ float shared_mem[];

    const half* x = input + pos * hidden_dim;
    half* y = output + pos * hidden_dim;

    // Step 1: Compute sum of squares
    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < hidden_dim; i += blockDim.x) {
        float val = __half2float(x[i]);
        sum_sq += val * val;
    }

    // Step 2: Block reduction
    shared_mem[tid] = sum_sq;
    __syncthreads();

    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_mem[tid] += shared_mem[tid + s];
        }
        __syncthreads();
    }

    // Step 3: Compute RMS and apply normalization
    float rms = rsqrtf(shared_mem[0] / hidden_dim + eps);

    for (uint32_t i = tid; i < hidden_dim; i += blockDim.x) {
        float val = __half2float(x[i]) * rms;
        y[i] = __float2half(val * __half2float(weight[i]));
    }
}
```

### 3. Create Launch Wrapper

The launch wrapper unpacks parameters and configures grid/block dimensions:

```cpp
void launch_rmsnorm_fp16(void** args, const KernelLaunchParams* params) {
    RMSNormParams* p = static_cast<RMSNormParams*>(args[0]);

    // Grid: one block per position
    dim3 grid(p->batch_size * p->seq_len);

    // Block: 256 threads (typical for reductions)
    dim3 block(256);

    // Shared memory for reduction
    size_t shared_mem = 256 * sizeof(float);

    rmsnorm_kernel_fp16<<<grid, block, shared_mem,
                          static_cast<cudaStream_t>(params->stream)>>>(
        p->input, p->weight, p->output, p->eps, p->hidden_dim
    );
}
```

### 4. Register Kernel

Add the kernel to the registry during initialization:

```cpp
class CudaKernelRegistry : public KernelRegistry {
    void register_builtin_kernels() {
        // RMSNorm FP16
        {
            KernelDesc desc = {};
            desc.kernel_id = static_cast<uint32_t>(KernelId::RMSNORM_FP16);
            desc.abi_major = ABI_MAJOR;
            desc.abi_minor = ABI_MINOR;
            desc.num_args = 1;  // Number of void* in args array
            desc.workspace_bytes = 0;  // Extra memory needed
            register_kernel(KernelId::RMSNORM_FP16, desc, launch_rmsnorm_fp16);
        }
    }
};
```

## Cross-Platform Kernels

### Using Platform Macros

Write kernels that work on both CUDA and ROCm:

```cpp
#include "gpuabi/platform.h"

GPU_GLOBAL_FUNC void my_kernel(/* args */) {
    // Thread indexing works identically
    uint32_t tid = threadIdx.x;
    uint32_t bid = blockIdx.x;

    GPU_SHARED float shared_data[256];

    // ... compute ...

    GPU_SYNCTHREADS();

    // ...
}
```

### Handling Warp/Wavefront Differences

CUDA warps are 32 threads; ROCm wavefronts are 64 threads:

```cpp
#include "gpuabi/platform.h"

GPU_GLOBAL_FUNC void reduce_kernel(/* args */) {
    // Use THREADS_PER_GROUP for warp/wavefront operations
    const uint32_t WARP_SIZE = THREADS_PER_GROUP;

    uint32_t lane = threadIdx.x % WARP_SIZE;
    uint32_t warp_id = threadIdx.x / WARP_SIZE;

    // Warp shuffle (requires backend-specific intrinsics)
#if defined(GPU_BACKEND_CUDA)
    float val = __shfl_xor_sync(0xffffffff, my_val, 1);
#elif defined(GPU_BACKEND_ROCM)
    float val = __shfl_xor(my_val, 1);
#endif
}
```

### Backend-Specific Code

When necessary, use preprocessor for vendor-specific code:

```cpp
void launch_my_kernel(void** args, const KernelLaunchParams* params) {
    MyParams* p = static_cast<MyParams*>(args[0]);

    dim3 grid = /* ... */;
    dim3 block = /* ... */;

#if defined(GPU_BACKEND_CUDA)
    my_kernel<<<grid, block, 0, static_cast<cudaStream_t>(params->stream)>>>(
        p->input, p->output, p->size
    );
#elif defined(GPU_BACKEND_ROCM)
    hipLaunchKernelGGL(my_kernel, grid, block, 0,
                       static_cast<hipStream_t>(params->stream),
                       p->input, p->output, p->size);
#endif
}
```

## Key Kernels

### Embedding Lookup

```cpp
struct EmbedParams {
    const uint32_t* token_ids;    // [batch_size, seq_len]
    const half* embed_table;      // [vocab_size, hidden_dim]
    half* output;                 // [batch_size, seq_len, hidden_dim]
    uint32_t batch_size;
    uint32_t seq_len;
    uint32_t vocab_size;
    uint32_t hidden_dim;
};

__global__ void embed_kernel_fp16(
    const uint32_t* token_ids,
    const half* embed_table,
    half* output,
    uint32_t seq_len,
    uint32_t hidden_dim
) {
    // Each block handles one token
    uint32_t token_idx = blockIdx.x;
    uint32_t tid = threadIdx.x;

    if (token_idx >= seq_len) return;

    uint32_t token_id = token_ids[token_idx];

    // Vectorized copy of embedding
    for (uint32_t i = tid; i < hidden_dim; i += blockDim.x) {
        output[token_idx * hidden_dim + i] =
            embed_table[token_id * hidden_dim + i];
    }
}
```

### Flash Attention

The attention kernels are the most complex. Key considerations:

1. **Prefill**: Full sequence attention with causal mask
2. **Decode**: Single query token against KV cache
3. **Paged KV**: Handle non-contiguous memory via page table

```cpp
struct AttentionPrefillParams {
    const half* q;                // [batch, seq, heads, head_dim]
    const half* k;                // [batch, seq, kv_heads, head_dim]
    const half* v;                // [batch, seq, kv_heads, head_dim]
    half* output;                 // [batch, seq, heads, head_dim]
    half* kv_cache;               // Paged KV cache
    const uint32_t* page_table;   // Page mapping
    float scale;                  // 1/sqrt(head_dim)
    uint32_t batch_size;
    uint32_t seq_len;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t page_size;
};
```

Flash Attention implementation requires:
- Tiled Q, K, V loading into shared memory
- Online softmax (running max and sum)
- Memory-efficient backward pass
- Paged KV cache lookup

Refer to the [Flash Attention paper](https://arxiv.org/abs/2205.14135) for algorithm details.

### SwiGLU MLP

LLaMA-style MLP with gated linear unit:

```cpp
struct MLPParams {
    const half* input;            // [batch, seq, hidden]
    const half* gate_weight;      // [intermediate, hidden]
    const half* up_weight;        // [intermediate, hidden]
    const half* down_weight;      // [hidden, intermediate]
    half* output;                 // [batch, seq, hidden]
    uint32_t batch_size;
    uint32_t seq_len;
    uint32_t hidden_dim;
    uint32_t intermediate_dim;
};

// Computation:
// gate = silu(x @ gate_weight.T)
// up = x @ up_weight.T
// output = (gate * up) @ down_weight.T
```

Consider fusing all three matmuls for better performance.

### Sampling Kernels

Sampling converts logits to token IDs:

```cpp
struct SampleParams {
    const float* logits;          // [batch, vocab_size]
    uint32_t* output_tokens;      // [batch]
    float* output_logprobs;       // [batch] (optional)
    float temperature;
    float top_p;
    uint32_t top_k;
    uint32_t batch_size;
    uint32_t vocab_size;
    uint64_t seed;                // RNG seed
};
```

**Greedy**: Find argmax
**Top-k**: Find top-k, softmax, sample
**Top-p**: Sort, cumsum, threshold, sample

## Performance Guidelines

### Memory Access

1. **Coalesce global memory**: Adjacent threads access adjacent memory
2. **Use vectorized loads**: `float4`, `half2` for bandwidth
3. **Minimize shared memory bank conflicts**: Pad arrays if needed

```cpp
// Good: Coalesced access
output[blockIdx.x * blockDim.x + threadIdx.x] = value;

// Bad: Strided access
output[threadIdx.x * stride] = value;
```

### Occupancy

1. **Register pressure**: Complex kernels use more registers, reducing occupancy
2. **Shared memory**: More shared memory = fewer concurrent blocks
3. **Block size**: 128-256 threads is often optimal

```cpp
// Check occupancy
int block_size = 256;
int min_grid_size;
cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &block_size,
                                    my_kernel, shared_mem, 0);
```

### Reductions

Use efficient parallel reduction patterns:

```cpp
// Warp-level reduction (no sync needed within warp)
for (int offset = 16; offset > 0; offset /= 2) {
    val += __shfl_down_sync(0xffffffff, val, offset);
}

// Block-level reduction
__shared__ float shared[32];  // One per warp
if (lane == 0) shared[warp_id] = val;
__syncthreads();

if (warp_id == 0) {
    val = (tid < num_warps) ? shared[tid] : 0;
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
}
```

### Tensor Cores (CUDA)

For matrix operations, use WMMA or cuBLAS:

```cpp
#include <mma.h>
using namespace nvcuda::wmma;

// Fragment declarations
fragment<matrix_a, 16, 16, 16, half, row_major> a_frag;
fragment<matrix_b, 16, 16, 16, half, col_major> b_frag;
fragment<accumulator, 16, 16, 16, float> c_frag;

// Load and compute
load_matrix_sync(a_frag, a_ptr, lda);
load_matrix_sync(b_frag, b_ptr, ldb);
fill_fragment(c_frag, 0.0f);
mma_sync(c_frag, a_frag, b_frag, c_frag);
store_matrix_sync(c_ptr, c_frag, ldc, mem_row_major);
```

### Matrix Cores (ROCm)

Use rocWMMA for AMD GPUs:

```cpp
#include <rocwmma/rocwmma.hpp>
using namespace rocwmma;

// Similar API to CUDA WMMA
fragment<matrix_a, 16, 16, 16, half, row_major> a_frag;
// ...
```

## Testing Kernels

### Unit Tests

Test kernels against reference implementations:

```cpp
TEST(KernelTest, RMSNormFP16) {
    // Setup
    std::vector<float> input(hidden_dim);
    std::vector<float> weight(hidden_dim);
    std::vector<float> expected(hidden_dim);

    // Initialize with known values
    for (int i = 0; i < hidden_dim; i++) {
        input[i] = static_cast<float>(i) / hidden_dim;
        weight[i] = 1.0f;
    }

    // Compute expected (CPU reference)
    float sum_sq = 0.0f;
    for (int i = 0; i < hidden_dim; i++) {
        sum_sq += input[i] * input[i];
    }
    float rms = 1.0f / std::sqrt(sum_sq / hidden_dim + eps);
    for (int i = 0; i < hidden_dim; i++) {
        expected[i] = input[i] * rms * weight[i];
    }

    // Run kernel
    // ... allocate device memory, copy, launch, copy back ...

    // Compare
    for (int i = 0; i < hidden_dim; i++) {
        EXPECT_NEAR(output[i], expected[i], 1e-3);
    }
}
```

### Performance Benchmarks

Measure kernel performance:

```cpp
// Warmup
for (int i = 0; i < 10; i++) {
    launch_kernel(args, &params);
}
cudaDeviceSynchronize();

// Benchmark
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

cudaEventRecord(start);
for (int i = 0; i < iterations; i++) {
    launch_kernel(args, &params);
}
cudaEventRecord(stop);
cudaEventSynchronize(stop);

float ms;
cudaEventElapsedTime(&ms, start, stop);
printf("Average: %.3f ms\n", ms / iterations);
```

## Adding a New Kernel

1. **Choose ID**: Pick unused ID in appropriate range
2. **Define params**: Create parameter struct in kernel source
3. **Implement kernel**: Write `__global__` function
4. **Create wrapper**: Write launch function
5. **Register**: Add to registry initialization
6. **Test**: Add unit test
7. **Document**: Update this guide if needed

Example checklist for adding `LAYERNORM_FP16`:

- [ ] Add `KernelId::LAYERNORM_FP16 = 210` to `kernel.h`
- [ ] Create `LayerNormParams` struct
- [ ] Implement `layernorm_kernel_fp16` kernel
- [ ] Create `launch_layernorm_fp16` wrapper
- [ ] Register in `CudaKernelRegistry::register_builtin_kernels()`
- [ ] Add to `HipKernelRegistry` for ROCm
- [ ] Write unit test in `tests/unit/test_kernel.cpp`

## Implemented Kernels

All Phase 1 kernels are complete for both CUDA (`src/kernel/kernels_cuda.cu`) and ROCm (`src/kernel/kernels_hip.cpp`):

| Kernel | ID | Description | Key Optimizations |
|--------|-----|-------------|-------------------|
| `EMBED_FP16` | 100 | Embedding lookup | Vectorized `half2` loads, coalesced access |
| `RMSNORM_FP16` | 200 | RMS normalization | Warp/wavefront reduction, FP16 I/O |
| `ATTN_PREFILL_FP16` | 300 | Flash Attention (prefill) | Tiled computation, online softmax, GQA support |
| `ATTN_DECODE_FP16` | 310 | Flash Attention (decode) | Paged KV cache, single-query optimization |
| `MLP_SWIGLU_FP16` | 400 | SwiGLU MLP | Fused gate/up projection, SiLU activation |
| `LM_HEAD_FP16` | 500 | Language model head | WMMA/MFMA tensor core acceleration |
| `SAMPLE_GREEDY` | 602 | Greedy sampling | Parallel argmax reduction |
| `SAMPLE_TOPK` | 600 | Top-k sampling | Partial sort, softmax, weighted sampling |
| `SAMPLE_TOPP` | 601 | Top-p (nucleus) sampling | Sort, cumsum, threshold, sampling |

### Flash Attention Implementation

The attention kernels implement Flash Attention v2 with:

- **Tiled Q/K/V**: Load tiles into shared memory for bandwidth efficiency
- **Online softmax**: Running max and sum to avoid materializing full attention matrix
- **Causal masking**: Efficient lower-triangular mask for autoregressive generation
- **GQA support**: Grouped Query Attention via `kv_group_size` parameter
- **Paged KV cache**: Page table indirection for variable sequence lengths

Source files:
- `src/kernel/flash_attention_cuda.cuh` - CUDA implementation with WMMA
- `src/kernel/flash_attention_hip.hpp` - ROCm implementation with MFMA

### Tensor Core Utilization

Matrix operations leverage hardware acceleration:

**CUDA (WMMA)**:
```cpp
#include <mma.h>
using namespace nvcuda::wmma;
fragment<matrix_a, 16, 16, 16, half, row_major> a_frag;
mma_sync(c_frag, a_frag, b_frag, c_frag);
```

**ROCm (MFMA)**:
```cpp
// Uses 64-wide wavefronts with matrix core intrinsics
// Configured for gfx90a (MI250) and gfx942 (MI300X)
```

## See Also

- [API Reference](api-reference.md) - Kernel registry API
- [Architecture Overview](architecture.md) - System design
- [Development Guide](development.md) - Build and test workflows
