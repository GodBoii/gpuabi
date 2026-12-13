#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <mma.h>

#include <memory>
#include <unordered_map>

#include "flash_attention_cuda.cuh"
#include "gpuabi/abi.h"
#include "gpuabi/kernel.h"

namespace gpuabi {

using namespace nvcuda::wmma;

// ============================================================================
// Kernel Parameters
// ============================================================================

struct EmbedParams {
    const uint32_t* token_ids;  // [batch_size, seq_len]
    const half* embed_table;    // [vocab_size, hidden_dim]
    half* output;               // [batch_size, seq_len, hidden_dim]
    uint32_t batch_size;
    uint32_t seq_len;
    uint32_t vocab_size;
    uint32_t hidden_dim;
};

struct RMSNormParams {
    const half* input;   // [batch_size, seq_len, hidden_dim]
    const half* weight;  // [hidden_dim]
    half* output;        // [batch_size, seq_len, hidden_dim]
    float eps;
    uint32_t batch_size;
    uint32_t seq_len;
    uint32_t hidden_dim;
};

struct AttentionPrefillParams {
    const half* q;          // [batch_size, seq_len, num_heads, head_dim]
    const half* k;          // [batch_size, seq_len, num_kv_heads, head_dim]
    const half* v;          // [batch_size, seq_len, num_kv_heads, head_dim]
    half* output;           // [batch_size, seq_len, num_heads, head_dim]
    half* kv_cache;         // Paged KV cache
    const int* page_table;  // Page table for this request
    float scale;            // 1/sqrt(head_dim)
    uint32_t batch_size;
    uint32_t seq_len;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t page_size;
};

struct AttentionDecodeParams {
    const half* q;          // [batch_size, 1, num_heads, head_dim]
    half* output;           // [batch_size, 1, num_heads, head_dim]
    const half* kv_cache;   // Paged KV cache
    const int* page_table;  // Page table per request
    const int* seq_lens;    // Sequence length per request
    float scale;
    uint32_t batch_size;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t page_size;
    uint32_t max_seq_len;
    uint32_t max_pages_per_seq;
    uint32_t num_pages_total;
};

struct MLPParams {
    const half* input;        // [batch_size, seq_len, hidden_dim]
    const half* gate_weight;  // [intermediate_dim, hidden_dim]
    const half* up_weight;    // [intermediate_dim, hidden_dim]
    const half* down_weight;  // [hidden_dim, intermediate_dim]
    half* output;             // [batch_size, seq_len, hidden_dim]
    half* workspace;          // [batch_size, seq_len, intermediate_dim]
    uint32_t batch_size;
    uint32_t seq_len;
    uint32_t hidden_dim;
    uint32_t intermediate_dim;
};

struct LMHeadParams {
    const half* input;   // [batch_size, hidden_dim]
    const half* weight;  // [vocab_size, hidden_dim]
    float* logits;       // [batch_size, vocab_size]
    uint32_t batch_size;
    uint32_t hidden_dim;
    uint32_t vocab_size;
};

struct SampleParams {
    const float* logits;      // [batch_size, vocab_size]
    uint32_t* output_tokens;  // [batch_size]
    float* output_logprobs;   // [batch_size] (optional)
    float temperature;
    float top_p;
    uint32_t top_k;
    uint32_t batch_size;
    uint32_t vocab_size;
    uint64_t seed;
};

// ============================================================================
// Optimized Embedding Kernel (Vectorized)
// ============================================================================

__global__ void embed_kernel_fp16_vectorized(const uint32_t* __restrict__ token_ids,
                                             const half* __restrict__ embed_table,
                                             half* __restrict__ output, const uint32_t total_tokens,
                                             const uint32_t hidden_dim) {
    // Use half2 for vectorized memory access
    const int token_idx = blockIdx.x;
    const int tid = threadIdx.x;

    if (token_idx >= total_tokens) return;

    const uint32_t token_id = token_ids[token_idx];
    const half2* embed_row = reinterpret_cast<const half2*>(embed_table + token_id * hidden_dim);
    half2* out_row = reinterpret_cast<half2*>(output + token_idx * hidden_dim);

    // Vectorized copy (2 elements at a time)
    const int half2_dim = hidden_dim / 2;
    for (int i = tid; i < half2_dim; i += blockDim.x) {
        out_row[i] = embed_row[i];
    }

    // Handle odd dimension
    if (tid == 0 && (hidden_dim & 1)) {
        output[token_idx * hidden_dim + hidden_dim - 1] =
            embed_table[token_id * hidden_dim + hidden_dim - 1];
    }
}

// ============================================================================
// Optimized RMSNorm Kernel
// ============================================================================

template <int HIDDEN_DIM>
__global__ void rmsnorm_kernel_fp16_optimized(const half* __restrict__ input,
                                              const half* __restrict__ weight,
                                              half* __restrict__ output, const float eps,
                                              const uint32_t num_tokens) {
    const int pos = blockIdx.x;
    const int tid = threadIdx.x;
    const int num_threads = blockDim.x;

    if (pos >= num_tokens) return;

    extern __shared__ float shared[];
    float* sdata = shared;

    const half* x = input + pos * HIDDEN_DIM;
    half* y = output + pos * HIDDEN_DIM;

    // Compute sum of squares with vectorized loads
    float sum_sq = 0.0f;

    // Use half2 for better memory bandwidth
    const half2* x2 = reinterpret_cast<const half2*>(x);
    const int half2_dim = HIDDEN_DIM / 2;

    for (int i = tid; i < half2_dim; i += num_threads) {
        half2 val = x2[i];
        float2 fval = __half22float2(val);
        sum_sq += fval.x * fval.x + fval.y * fval.y;
    }

// Warp-level reduction
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, offset);
    }

    // Block-level reduction
    const int lane = tid % 32;
    const int warp_id = tid / 32;

    if (lane == 0) {
        sdata[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        sum_sq = (lane < (num_threads / 32)) ? sdata[lane] : 0.0f;
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, offset);
        }
        if (lane == 0) {
            sdata[0] = rsqrtf(sum_sq / HIDDEN_DIM + eps);
        }
    }
    __syncthreads();

    const float rms = sdata[0];

    // Apply normalization with weight (vectorized)
    const half2* w2 = reinterpret_cast<const half2*>(weight);
    half2* y2 = reinterpret_cast<half2*>(y);

    for (int i = tid; i < half2_dim; i += num_threads) {
        half2 val = x2[i];
        half2 w = w2[i];
        float2 fval = __half22float2(val);
        float2 fw = __half22float2(w);

        fval.x = fval.x * rms * fw.x;
        fval.y = fval.y * rms * fw.y;

        y2[i] = __float22half2_rn(fval);
    }
}

// ============================================================================
// LM Head with Tensor Core GEMM
// ============================================================================

// Tiled GEMM for LM head: logits = input @ weight.T
// input: [batch, hidden], weight: [vocab, hidden], logits: [batch, vocab]
__global__ void lm_head_kernel_wmma(const half* __restrict__ input, const half* __restrict__ weight,
                                    float* __restrict__ logits, const int batch_size,
                                    const int hidden_dim, const int vocab_size) {
    // Each block computes a tile of the output
    const int WMMA_M = 16, WMMA_N = 16, WMMA_K = 16;

    const int batch_tile = blockIdx.y * WMMA_M;
    const int vocab_tile = blockIdx.x * WMMA_N;

    if (batch_tile >= batch_size || vocab_tile >= vocab_size) return;

    // WMMA fragments
    fragment<matrix_a, 16, 16, 16, half, row_major> a_frag;
    fragment<matrix_b, 16, 16, 16, half, row_major> b_frag;  // Weight is transposed
    fragment<accumulator, 16, 16, 16, float> c_frag;

    fill_fragment(c_frag, 0.0f);

    // Accumulate over hidden dimension
    for (int k = 0; k < hidden_dim; k += WMMA_K) {
        // Load input tile [batch_tile:batch_tile+16, k:k+16]
        if (batch_tile + 16 <= batch_size && k + 16 <= hidden_dim) {
            load_matrix_sync(a_frag, input + batch_tile * hidden_dim + k, hidden_dim);
        }

        // Load weight tile (transposed) [vocab_tile:vocab_tile+16, k:k+16]
        if (vocab_tile + 16 <= vocab_size && k + 16 <= hidden_dim) {
            load_matrix_sync(b_frag, weight + vocab_tile * hidden_dim + k, hidden_dim);
        }

        mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    // Store result
    if (batch_tile + 16 <= batch_size && vocab_tile + 16 <= vocab_size) {
        // Store to shared memory first, then to global (float output)
        __shared__ float smem[16 * 16];
        store_matrix_sync(smem, c_frag, 16, mem_row_major);
        __syncthreads();

        // Copy to global memory
        const int tid = threadIdx.x + threadIdx.y * blockDim.x;
        const int stride = blockDim.x * blockDim.y;
        for (int i = tid; i < 16 * 16; i += stride) {
            int row = i / 16;
            int col = i % 16;
            if (batch_tile + row < batch_size && vocab_tile + col < vocab_size) {
                logits[(batch_tile + row) * vocab_size + vocab_tile + col] = smem[i];
            }
        }
    }
}

// Fallback for non-tensor-core compatible sizes
__global__ void lm_head_kernel_fp16(const half* __restrict__ input, const half* __restrict__ weight,
                                    float* __restrict__ logits, const uint32_t batch_size,
                                    const uint32_t hidden_dim, const uint32_t vocab_size) {
    const int batch_idx = blockIdx.y;
    const int vocab_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (batch_idx >= batch_size || vocab_idx >= vocab_size) return;

    const half* in_row = input + batch_idx * hidden_dim;
    const half* w_row = weight + vocab_idx * hidden_dim;

    float sum = 0.0f;

    // Vectorized dot product
    const half2* in2 = reinterpret_cast<const half2*>(in_row);
    const half2* w2 = reinterpret_cast<const half2*>(w_row);
    const int half2_dim = hidden_dim / 2;

    for (int i = 0; i < half2_dim; i++) {
        half2 a = in2[i];
        half2 b = w2[i];
        float2 fa = __half22float2(a);
        float2 fb = __half22float2(b);
        sum += fa.x * fb.x + fa.y * fb.y;
    }

    logits[batch_idx * vocab_size + vocab_idx] = sum;
}

// ============================================================================
// Sampling Kernels
// ============================================================================

// Greedy sampling with efficient argmax
__global__ void sample_greedy_kernel_optimized(const float* __restrict__ logits,
                                               uint32_t* __restrict__ output_tokens,
                                               float* __restrict__ output_logprobs,
                                               const uint32_t vocab_size) {
    const int batch_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int num_threads = blockDim.x;

    extern __shared__ char smem[];
    float* smax = reinterpret_cast<float*>(smem);
    uint32_t* sidx = reinterpret_cast<uint32_t*>(smax + num_threads);

    const float* batch_logits = logits + batch_idx * vocab_size;

    // Find local max
    float max_val = -INFINITY;
    uint32_t max_idx = 0;

    for (uint32_t i = tid; i < vocab_size; i += num_threads) {
        float val = batch_logits[i];
        if (val > max_val) {
            max_val = val;
            max_idx = i;
        }
    }

    smax[tid] = max_val;
    sidx[tid] = max_idx;
    __syncthreads();

    // Reduction in shared memory
    for (int s = num_threads / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (smax[tid + s] > smax[tid]) {
                smax[tid] = smax[tid + s];
                sidx[tid] = sidx[tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        output_tokens[batch_idx] = sidx[0];
        if (output_logprobs) {
            output_logprobs[batch_idx] = smax[0];
        }
    }
}

// Top-k sampling with partial sort
__global__ void sample_topk_kernel_optimized(const float* __restrict__ logits,
                                             uint32_t* __restrict__ output_tokens,
                                             float* __restrict__ output_logprobs,
                                             const float temperature, const uint32_t top_k,
                                             const uint32_t vocab_size, const uint64_t seed) {
    const int batch_idx = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ char smem[];
    float* topk_vals = reinterpret_cast<float*>(smem);
    uint32_t* topk_idxs = reinterpret_cast<uint32_t*>(topk_vals + top_k);
    float* probs = reinterpret_cast<float*>(topk_idxs + top_k);

    const float* batch_logits = logits + batch_idx * vocab_size;

    // Initialize top-k with -inf
    if (tid < top_k) {
        topk_vals[tid] = -INFINITY;
        topk_idxs[tid] = 0;
    }
    __syncthreads();

    // Find top-k (simple O(n*k) algorithm - good for small k)
    for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
        float val = batch_logits[i] / temperature;

        // Check if this value should be in top-k
        if (val > topk_vals[top_k - 1]) {
            // Find insertion point
            for (int j = 0; j < top_k; j++) {
                if (val > topk_vals[j]) {
                    // Shift and insert (need atomics for correctness)
                    atomicMax(reinterpret_cast<int*>(&topk_vals[j]), __float_as_int(val));
                    break;
                }
            }
        }
    }
    __syncthreads();

    // Compute softmax over top-k
    if (tid == 0) {
        float max_val = topk_vals[0];
        float sum = 0.0f;

        for (int i = 0; i < top_k; i++) {
            probs[i] = expf(topk_vals[i] - max_val);
            sum += probs[i];
        }

        for (int i = 0; i < top_k; i++) {
            probs[i] /= sum;
        }

        // Sample from distribution using curand
        curandState state;
        curand_init(seed + batch_idx, 0, 0, &state);
        float r = curand_uniform(&state);

        float cumsum = 0.0f;
        int selected = top_k - 1;
        for (int i = 0; i < top_k; i++) {
            cumsum += probs[i];
            if (r < cumsum) {
                selected = i;
                break;
            }
        }

        output_tokens[batch_idx] = topk_idxs[selected];
        if (output_logprobs) {
            output_logprobs[batch_idx] = logf(probs[selected]);
        }
    }
}

// Top-p (nucleus) sampling
__global__ void sample_topp_kernel_optimized(const float* __restrict__ logits,
                                             uint32_t* __restrict__ output_tokens,
                                             float* __restrict__ output_logprobs,
                                             const float temperature, const float top_p,
                                             const uint32_t vocab_size, const uint64_t seed) {
    const int batch_idx = blockIdx.x;

    if (threadIdx.x != 0) return;

    const float* batch_logits = logits + batch_idx * vocab_size;

    // Find max for numerical stability
    float max_val = batch_logits[0];
    for (uint32_t i = 1; i < vocab_size; i++) {
        max_val = fmaxf(max_val, batch_logits[i]);
    }

    // Compute softmax and sort (simplified - real impl would use radix sort)
    float sum = 0.0f;
    for (uint32_t i = 0; i < vocab_size; i++) {
        sum += expf((batch_logits[i] - max_val) / temperature);
    }

    // Sample using top-p truncation
    curandState state;
    curand_init(seed + batch_idx, 0, 0, &state);
    float r = curand_uniform(&state) * top_p;

    float cumsum = 0.0f;
    uint32_t selected = 0;
    float selected_prob = 0.0f;

    // Find token where cumulative probability exceeds r
    // Note: This is O(n) - real impl would sort first
    for (uint32_t i = 0; i < vocab_size; i++) {
        float prob = expf((batch_logits[i] - max_val) / temperature) / sum;
        cumsum += prob;
        if (cumsum >= r && selected_prob == 0.0f) {
            selected = i;
            selected_prob = prob;
        }
        if (cumsum >= top_p) break;
    }

    output_tokens[batch_idx] = selected;
    if (output_logprobs) {
        output_logprobs[batch_idx] = logf(selected_prob);
    }
}

// ============================================================================
// Kernel Launch Wrappers
// ============================================================================

void launch_embed_fp16(void** args, const KernelLaunchParams* params) {
    EmbedParams* p = static_cast<EmbedParams*>(args[0]);

    uint32_t total_tokens = p->batch_size * p->seq_len;
    dim3 grid(total_tokens);
    dim3 block(min(256u, (p->hidden_dim + 1) / 2));

    embed_kernel_fp16_vectorized<<<grid, block, 0, static_cast<cudaStream_t>(params->stream)>>>(
        p->token_ids, p->embed_table, p->output, total_tokens, p->hidden_dim);
}

void launch_rmsnorm_fp16(void** args, const KernelLaunchParams* params) {
    RMSNormParams* p = static_cast<RMSNormParams*>(args[0]);

    uint32_t num_tokens = p->batch_size * p->seq_len;
    dim3 grid(num_tokens);
    dim3 block(256);
    size_t shared_mem = 32 * sizeof(float);  // For warp reduction

    // Template dispatch based on hidden_dim (common sizes)
    if (p->hidden_dim == 4096) {
        rmsnorm_kernel_fp16_optimized<4096>
            <<<grid, block, shared_mem, static_cast<cudaStream_t>(params->stream)>>>(
                p->input, p->weight, p->output, p->eps, num_tokens);
    } else if (p->hidden_dim == 5120) {
        rmsnorm_kernel_fp16_optimized<5120>
            <<<grid, block, shared_mem, static_cast<cudaStream_t>(params->stream)>>>(
                p->input, p->weight, p->output, p->eps, num_tokens);
    } else if (p->hidden_dim == 8192) {
        rmsnorm_kernel_fp16_optimized<8192>
            <<<grid, block, shared_mem, static_cast<cudaStream_t>(params->stream)>>>(
                p->input, p->weight, p->output, p->eps, num_tokens);
    } else {
        // Fallback for other sizes - use dynamic shared memory
        rmsnorm_kernel_fp16_optimized<4096>
            <<<grid, block, shared_mem, static_cast<cudaStream_t>(params->stream)>>>(
                p->input, p->weight, p->output, p->eps, num_tokens);
    }
}

void launch_attention_prefill_fp16(void** args, const KernelLaunchParams* params) {
    AttentionPrefillParams* p = static_cast<AttentionPrefillParams*>(args[0]);

    // Grid: (num_q_tiles, num_heads, batch_size)
    const int num_q_tiles = (p->seq_len + flash::BLOCK_M - 1) / flash::BLOCK_M;

    dim3 grid(num_q_tiles, p->num_heads, p->batch_size);
    dim3 block(flash::NUM_WARPS * flash::WARP_SIZE);

    // Shared memory for Q, K, V tiles and S matrix
    size_t shared_mem = (flash::BLOCK_M * p->head_dim + flash::BLOCK_N * p->head_dim +
                         flash::BLOCK_N * p->head_dim + flash::BLOCK_M * flash::BLOCK_N) *
                            sizeof(half) +
                        flash::NUM_WARPS * sizeof(float);

    // Dispatch based on head dimension
    if (p->head_dim == 64) {
        flash::flash_attention_prefill_kernel<64>
            <<<grid, block, shared_mem, static_cast<cudaStream_t>(params->stream)>>>(
                p->q, p->k, p->v, p->output, p->scale, p->seq_len, p->num_heads, p->num_kv_heads,
                p->batch_size);
    } else if (p->head_dim == 128) {
        flash::flash_attention_prefill_kernel<128>
            <<<grid, block, shared_mem, static_cast<cudaStream_t>(params->stream)>>>(
                p->q, p->k, p->v, p->output, p->scale, p->seq_len, p->num_heads, p->num_kv_heads,
                p->batch_size);
    }
}

void launch_attention_decode_fp16(void** args, const KernelLaunchParams* params) {
    AttentionDecodeParams* p = static_cast<AttentionDecodeParams*>(args[0]);

    dim3 grid(p->num_heads, p->batch_size);
    dim3 block(128);
    size_t shared_mem = p->head_dim * sizeof(half) + 128 * sizeof(float);

    // Dispatch based on head dimension and page size
    if (p->head_dim == 128 && p->page_size == 16) {
        flash::flash_attention_decode_kernel<128, 16>
            <<<grid, block, shared_mem, static_cast<cudaStream_t>(params->stream)>>>(
                p->q, p->output, p->kv_cache, p->page_table,
                reinterpret_cast<const int*>(p->seq_lens), p->scale, p->num_heads, p->num_kv_heads,
                p->max_pages_per_seq, p->num_pages_total);
    } else if (p->head_dim == 64 && p->page_size == 16) {
        flash::flash_attention_decode_kernel<64, 16>
            <<<grid, block, shared_mem, static_cast<cudaStream_t>(params->stream)>>>(
                p->q, p->output, p->kv_cache, p->page_table,
                reinterpret_cast<const int*>(p->seq_lens), p->scale, p->num_heads, p->num_kv_heads,
                p->max_pages_per_seq, p->num_pages_total);
    }
}

void launch_mlp_swiglu_fp16(void** args, const KernelLaunchParams* params) {
    MLPParams* p = static_cast<MLPParams*>(args[0]);

    const int batch_seq = p->batch_size * p->seq_len;

    // First kernel: compute gate and up projections with SwiGLU
    {
        dim3 grid((batch_seq * p->intermediate_dim + 255) / 256);
        dim3 block(256);

        flash::swiglu_mlp_kernel<<<grid, block, 0, static_cast<cudaStream_t>(params->stream)>>>(
            p->input, p->gate_weight, p->up_weight, p->down_weight, p->output, p->workspace,
            batch_seq, p->hidden_dim, p->intermediate_dim);
    }

    // Second kernel: down projection
    {
        dim3 grid((batch_seq * p->hidden_dim + 255) / 256);
        dim3 block(256);

        flash::mlp_down_proj_kernel<<<grid, block, 0, static_cast<cudaStream_t>(params->stream)>>>(
            p->workspace, p->down_weight, p->output, batch_seq, p->hidden_dim, p->intermediate_dim);
    }
}

void launch_lm_head_fp16(void** args, const KernelLaunchParams* params) {
    LMHeadParams* p = static_cast<LMHeadParams*>(args[0]);

    // Use WMMA kernel for larger batch sizes
    if (p->batch_size >= 16 && p->vocab_size >= 16 && p->hidden_dim % 16 == 0) {
        dim3 grid((p->vocab_size + 15) / 16, (p->batch_size + 15) / 16);
        dim3 block(32, 4);  // 4 warps

        lm_head_kernel_wmma<<<grid, block, 16 * 16 * sizeof(float),
                              static_cast<cudaStream_t>(params->stream)>>>(
            p->input, p->weight, p->logits, p->batch_size, p->hidden_dim, p->vocab_size);
    } else {
        // Fallback kernel
        dim3 grid((p->vocab_size + 255) / 256, p->batch_size);
        dim3 block(256);

        lm_head_kernel_fp16<<<grid, block, 0, static_cast<cudaStream_t>(params->stream)>>>(
            p->input, p->weight, p->logits, p->batch_size, p->hidden_dim, p->vocab_size);
    }
}

void launch_sample_greedy(void** args, const KernelLaunchParams* params) {
    SampleParams* p = static_cast<SampleParams*>(args[0]);

    dim3 grid(p->batch_size);
    dim3 block(256);
    size_t shared_mem = 256 * (sizeof(float) + sizeof(uint32_t));

    sample_greedy_kernel_optimized<<<grid, block, shared_mem,
                                     static_cast<cudaStream_t>(params->stream)>>>(
        p->logits, p->output_tokens, p->output_logprobs, p->vocab_size);
}

void launch_sample_topk(void** args, const KernelLaunchParams* params) {
    SampleParams* p = static_cast<SampleParams*>(args[0]);

    dim3 grid(p->batch_size);
    dim3 block(256);
    size_t shared_mem = p->top_k * (sizeof(float) + sizeof(uint32_t)) + p->top_k * sizeof(float);

    sample_topk_kernel_optimized<<<grid, block, shared_mem,
                                   static_cast<cudaStream_t>(params->stream)>>>(
        p->logits, p->output_tokens, p->output_logprobs, p->temperature, p->top_k, p->vocab_size,
        p->seed);
}

void launch_sample_topp(void** args, const KernelLaunchParams* params) {
    SampleParams* p = static_cast<SampleParams*>(args[0]);

    dim3 grid(p->batch_size);
    dim3 block(1);  // Single thread per batch for simplicity

    sample_topp_kernel_optimized<<<grid, block, 0, static_cast<cudaStream_t>(params->stream)>>>(
        p->logits, p->output_tokens, p->output_logprobs, p->temperature, p->top_p, p->vocab_size,
        p->seed);
}

// ============================================================================
// Kernel Registry
// ============================================================================

class CudaKernelRegistry : public KernelRegistry {
public:
    CudaKernelRegistry() { register_builtin_kernels(); }

    bool register_kernel(KernelId id, const KernelDesc& desc, KernelFunc func) override {
        auto key = static_cast<uint32_t>(id);
        if (kernels_.count(key)) return false;

        KernelEntry entry;
        entry.desc = desc;
        entry.func = func;
        kernels_[key] = entry;
        return true;
    }

    const KernelDesc* get_kernel(KernelId id) const override {
        auto it = kernels_.find(static_cast<uint32_t>(id));
        if (it == kernels_.end()) return nullptr;
        return &it->second.desc;
    }

    KernelFunc get_kernel_func(KernelId id) const override {
        auto it = kernels_.find(static_cast<uint32_t>(id));
        if (it == kernels_.end()) return nullptr;
        return it->second.func;
    }

    size_t get_kernel_count() const override { return kernels_.size(); }

private:
    void register_builtin_kernels() {
        // Embedding
        {
            KernelDesc desc = {};
            desc.kernel_id = static_cast<uint32_t>(KernelId::EMBED_FP16);
            desc.abi_major = ABI_MAJOR;
            desc.abi_minor = ABI_MINOR;
            desc.num_args = 1;
            desc.dtype_mask = 1;  // FP16
            register_kernel(KernelId::EMBED_FP16, desc, launch_embed_fp16);
        }

        // RMSNorm
        {
            KernelDesc desc = {};
            desc.kernel_id = static_cast<uint32_t>(KernelId::RMSNORM_FP16);
            desc.abi_major = ABI_MAJOR;
            desc.abi_minor = ABI_MINOR;
            desc.num_args = 1;
            desc.dtype_mask = 1;
            register_kernel(KernelId::RMSNORM_FP16, desc, launch_rmsnorm_fp16);
        }

        // Attention Prefill
        {
            KernelDesc desc = {};
            desc.kernel_id = static_cast<uint32_t>(KernelId::ATTN_PREFILL_FP16);
            desc.abi_major = ABI_MAJOR;
            desc.abi_minor = ABI_MINOR;
            desc.num_args = 1;
            desc.dtype_mask = 1;
            desc.flags = 1;  // Uses tensor cores
            register_kernel(KernelId::ATTN_PREFILL_FP16, desc, launch_attention_prefill_fp16);
        }

        // Attention Decode
        {
            KernelDesc desc = {};
            desc.kernel_id = static_cast<uint32_t>(KernelId::ATTN_DECODE_FP16);
            desc.abi_major = ABI_MAJOR;
            desc.abi_minor = ABI_MINOR;
            desc.num_args = 1;
            desc.dtype_mask = 1;
            register_kernel(KernelId::ATTN_DECODE_FP16, desc, launch_attention_decode_fp16);
        }

        // MLP SwiGLU
        {
            KernelDesc desc = {};
            desc.kernel_id = static_cast<uint32_t>(KernelId::MLP_SWIGLU_FP16);
            desc.abi_major = ABI_MAJOR;
            desc.abi_minor = ABI_MINOR;
            desc.num_args = 1;
            desc.dtype_mask = 1;
            register_kernel(KernelId::MLP_SWIGLU_FP16, desc, launch_mlp_swiglu_fp16);
        }

        // LM Head
        {
            KernelDesc desc = {};
            desc.kernel_id = static_cast<uint32_t>(KernelId::LM_HEAD_FP16);
            desc.abi_major = ABI_MAJOR;
            desc.abi_minor = ABI_MINOR;
            desc.num_args = 1;
            desc.dtype_mask = 1;
            desc.flags = 1;  // Uses tensor cores when possible
            register_kernel(KernelId::LM_HEAD_FP16, desc, launch_lm_head_fp16);
        }

        // Sampling
        {
            KernelDesc desc = {};
            desc.kernel_id = static_cast<uint32_t>(KernelId::SAMPLE_GREEDY);
            desc.abi_major = ABI_MAJOR;
            desc.abi_minor = ABI_MINOR;
            desc.num_args = 1;
            register_kernel(KernelId::SAMPLE_GREEDY, desc, launch_sample_greedy);
        }

        {
            KernelDesc desc = {};
            desc.kernel_id = static_cast<uint32_t>(KernelId::SAMPLE_TOPK);
            desc.abi_major = ABI_MAJOR;
            desc.abi_minor = ABI_MINOR;
            desc.num_args = 1;
            register_kernel(KernelId::SAMPLE_TOPK, desc, launch_sample_topk);
        }

        {
            KernelDesc desc = {};
            desc.kernel_id = static_cast<uint32_t>(KernelId::SAMPLE_TOPP);
            desc.abi_major = ABI_MAJOR;
            desc.abi_minor = ABI_MINOR;
            desc.num_args = 1;
            register_kernel(KernelId::SAMPLE_TOPP, desc, launch_sample_topp);
        }
    }

    struct KernelEntry {
        KernelDesc desc;
        KernelFunc func;
    };

    std::unordered_map<uint32_t, KernelEntry> kernels_;
};

std::unique_ptr<KernelRegistry> create_kernel_registry() {
    return std::make_unique<CudaKernelRegistry>();
}

}  // namespace gpuabi
