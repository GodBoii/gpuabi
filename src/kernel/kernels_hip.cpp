#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hiprand/hiprand_kernel.h>

#include <cmath>
#include <memory>
#include <unordered_map>

#include "flash_attention_hip.hpp"
#include "gpuabi/abi.h"
#include "gpuabi/kernel.h"

namespace gpuabi {

// ============================================================================
// Kernel Parameters (same as CUDA)
// ============================================================================

struct EmbedParams {
    const uint32_t* token_ids;
    const __half* embed_table;
    __half* output;
    uint32_t batch_size;
    uint32_t seq_len;
    uint32_t vocab_size;
    uint32_t hidden_dim;
};

struct RMSNormParams {
    const __half* input;
    const __half* weight;
    __half* output;
    float eps;
    uint32_t batch_size;
    uint32_t seq_len;
    uint32_t hidden_dim;
};

struct AttentionPrefillParams {
    const __half* q;
    const __half* k;
    const __half* v;
    __half* output;
    __half* kv_cache;
    const int* page_table;
    float scale;
    uint32_t batch_size;
    uint32_t seq_len;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t page_size;
};

struct AttentionDecodeParams {
    const __half* q;
    __half* output;
    const __half* kv_cache;
    const int* page_table;
    const int* seq_lens;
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
    const __half* input;
    const __half* gate_weight;
    const __half* up_weight;
    const __half* down_weight;
    __half* output;
    __half* workspace;
    uint32_t batch_size;
    uint32_t seq_len;
    uint32_t hidden_dim;
    uint32_t intermediate_dim;
};

struct LMHeadParams {
    const __half* input;
    const __half* weight;
    float* logits;
    uint32_t batch_size;
    uint32_t hidden_dim;
    uint32_t vocab_size;
};

struct SampleParams {
    const float* logits;
    uint32_t* output_tokens;
    float* output_logprobs;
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

__global__ void embed_kernel_fp16_hip(const uint32_t* __restrict__ token_ids,
                                      const __half* __restrict__ embed_table,
                                      __half* __restrict__ output, const uint32_t total_tokens,
                                      const uint32_t hidden_dim) {
    const int token_idx = blockIdx.x;
    const int tid = threadIdx.x;

    if (token_idx >= total_tokens) return;

    const uint32_t token_id = token_ids[token_idx];

    // Vectorized copy
    for (int i = tid; i < hidden_dim; i += blockDim.x) {
        output[token_idx * hidden_dim + i] = embed_table[token_id * hidden_dim + i];
    }
}

// ============================================================================
// Optimized RMSNorm Kernel
// ============================================================================

template <int HIDDEN_DIM>
__global__ void rmsnorm_kernel_fp16_hip(const __half* __restrict__ input,
                                        const __half* __restrict__ weight,
                                        __half* __restrict__ output, const float eps,
                                        const uint32_t num_tokens) {
    const int pos = blockIdx.x;
    const int tid = threadIdx.x;
    const int num_threads = blockDim.x;

    if (pos >= num_tokens) return;

    extern __shared__ float shared[];
    float* sdata = shared;

    const __half* x = input + pos * HIDDEN_DIM;
    __half* y = output + pos * HIDDEN_DIM;

    // Compute sum of squares
    float sum_sq = 0.0f;
    for (int i = tid; i < HIDDEN_DIM; i += num_threads) {
        float val = __half2float(x[i]);
        sum_sq += val * val;
    }

// Warp-level reduction (64-wide wavefront on AMD)
#pragma unroll
    for (int offset = 32; offset > 0; offset /= 2) {
        sum_sq += __shfl_xor(sum_sq, offset);
    }

    // Block-level reduction
    const int lane = tid % 64;
    const int warp_id = tid / 64;

    if (lane == 0) {
        sdata[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0 && lane < (num_threads / 64)) {
        sum_sq = sdata[lane];
#pragma unroll
        for (int offset = 32; offset > 0; offset /= 2) {
            sum_sq += __shfl_xor(sum_sq, offset);
        }
        if (lane == 0) {
            sdata[0] = rsqrtf(sum_sq / HIDDEN_DIM + eps);
        }
    }
    __syncthreads();

    const float rms = sdata[0];

    // Apply normalization with weight
    for (int i = tid; i < HIDDEN_DIM; i += num_threads) {
        float val = __half2float(x[i]) * rms;
        y[i] = __float2half(val * __half2float(weight[i]));
    }
}

// ============================================================================
// LM Head GEMM
// ============================================================================

__global__ void lm_head_kernel_fp16_hip(const __half* __restrict__ input,
                                        const __half* __restrict__ weight,
                                        float* __restrict__ logits, const uint32_t batch_size,
                                        const uint32_t hidden_dim, const uint32_t vocab_size) {
    const int batch_idx = blockIdx.y;
    const int vocab_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (batch_idx >= batch_size || vocab_idx >= vocab_size) return;

    const __half* in_row = input + batch_idx * hidden_dim;
    const __half* w_row = weight + vocab_idx * hidden_dim;

    float sum = 0.0f;
    for (int i = 0; i < hidden_dim; i++) {
        float a = __half2float(in_row[i]);
        float b = __half2float(w_row[i]);
        sum += a * b;
    }

    logits[batch_idx * vocab_size + vocab_idx] = sum;
}

// ============================================================================
// Sampling Kernels
// ============================================================================

__global__ void sample_greedy_kernel_hip(const float* __restrict__ logits,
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

    // Reduction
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

__global__ void sample_topk_kernel_hip(const float* __restrict__ logits,
                                       uint32_t* __restrict__ output_tokens,
                                       float* __restrict__ output_logprobs, const float temperature,
                                       const uint32_t top_k, const uint32_t vocab_size,
                                       const uint64_t seed) {
    const int batch_idx = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ char smem[];
    float* topk_vals = reinterpret_cast<float*>(smem);
    uint32_t* topk_idxs = reinterpret_cast<uint32_t*>(topk_vals + top_k);
    float* probs = reinterpret_cast<float*>(topk_idxs + top_k);

    const float* batch_logits = logits + batch_idx * vocab_size;

    if (tid < top_k) {
        topk_vals[tid] = -INFINITY;
        topk_idxs[tid] = 0;
    }
    __syncthreads();

    // Simple top-k finding
    for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
        float val = batch_logits[i] / temperature;
        if (val > topk_vals[top_k - 1]) {
            for (int j = 0; j < top_k; j++) {
                if (val > topk_vals[j]) {
                    atomicMax(reinterpret_cast<int*>(&topk_vals[j]), __float_as_int(val));
                    break;
                }
            }
        }
    }
    __syncthreads();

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

        hiprandState state;
        hiprand_init(seed + batch_idx, 0, 0, &state);
        float r = hiprand_uniform(&state);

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

__global__ void sample_topp_kernel_hip(const float* __restrict__ logits,
                                       uint32_t* __restrict__ output_tokens,
                                       float* __restrict__ output_logprobs, const float temperature,
                                       const float top_p, const uint32_t vocab_size,
                                       const uint64_t seed) {
    const int batch_idx = blockIdx.x;

    if (threadIdx.x != 0) return;

    const float* batch_logits = logits + batch_idx * vocab_size;

    float max_val = batch_logits[0];
    for (uint32_t i = 1; i < vocab_size; i++) {
        max_val = fmaxf(max_val, batch_logits[i]);
    }

    float sum = 0.0f;
    for (uint32_t i = 0; i < vocab_size; i++) {
        sum += expf((batch_logits[i] - max_val) / temperature);
    }

    hiprandState state;
    hiprand_init(seed + batch_idx, 0, 0, &state);
    float r = hiprand_uniform(&state) * top_p;

    float cumsum = 0.0f;
    uint32_t selected = 0;
    float selected_prob = 0.0f;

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
    dim3 block(min(256u, p->hidden_dim));

    hipLaunchKernelGGL(embed_kernel_fp16_hip, grid, block, 0,
                       static_cast<hipStream_t>(params->stream), p->token_ids, p->embed_table,
                       p->output, total_tokens, p->hidden_dim);
}

void launch_rmsnorm_fp16(void** args, const KernelLaunchParams* params) {
    RMSNormParams* p = static_cast<RMSNormParams*>(args[0]);

    uint32_t num_tokens = p->batch_size * p->seq_len;
    dim3 grid(num_tokens);
    dim3 block(256);
    size_t shared_mem = 32 * sizeof(float);

    if (p->hidden_dim == 4096) {
        hipLaunchKernelGGL(rmsnorm_kernel_fp16_hip<4096>, grid, block, shared_mem,
                           static_cast<hipStream_t>(params->stream), p->input, p->weight, p->output,
                           p->eps, num_tokens);
    } else if (p->hidden_dim == 8192) {
        hipLaunchKernelGGL(rmsnorm_kernel_fp16_hip<8192>, grid, block, shared_mem,
                           static_cast<hipStream_t>(params->stream), p->input, p->weight, p->output,
                           p->eps, num_tokens);
    } else {
        hipLaunchKernelGGL(rmsnorm_kernel_fp16_hip<4096>, grid, block, shared_mem,
                           static_cast<hipStream_t>(params->stream), p->input, p->weight, p->output,
                           p->eps, num_tokens);
    }
}

void launch_attention_prefill_fp16(void** args, const KernelLaunchParams* params) {
    AttentionPrefillParams* p = static_cast<AttentionPrefillParams*>(args[0]);

    const int num_q_tiles = (p->seq_len + flash_hip::BLOCK_M - 1) / flash_hip::BLOCK_M;

    dim3 grid(num_q_tiles, p->num_heads, p->batch_size);
    dim3 block(flash_hip::NUM_WARPS * flash_hip::WARP_SIZE);

    size_t shared_mem =
        (flash_hip::BLOCK_M * p->head_dim + flash_hip::BLOCK_N * p->head_dim +
         flash_hip::BLOCK_N * p->head_dim + flash_hip::BLOCK_M * flash_hip::BLOCK_N) *
            sizeof(__half) +
        flash_hip::NUM_WARPS * sizeof(float);

    if (p->head_dim == 64) {
        hipLaunchKernelGGL(flash_hip::flash_attention_prefill_kernel_hip<64>, grid, block,
                           shared_mem, static_cast<hipStream_t>(params->stream), p->q, p->k, p->v,
                           p->output, p->scale, p->seq_len, p->num_heads, p->num_kv_heads,
                           p->batch_size);
    } else if (p->head_dim == 128) {
        hipLaunchKernelGGL(flash_hip::flash_attention_prefill_kernel_hip<128>, grid, block,
                           shared_mem, static_cast<hipStream_t>(params->stream), p->q, p->k, p->v,
                           p->output, p->scale, p->seq_len, p->num_heads, p->num_kv_heads,
                           p->batch_size);
    }
}

void launch_attention_decode_fp16(void** args, const KernelLaunchParams* params) {
    AttentionDecodeParams* p = static_cast<AttentionDecodeParams*>(args[0]);

    dim3 grid(p->num_heads, p->batch_size);
    dim3 block(128);
    size_t shared_mem = p->head_dim * sizeof(__half) + 128 * sizeof(float);

    if (p->head_dim == 128 && p->page_size == 16) {
        hipLaunchKernelGGL(flash_hip::flash_attention_decode_kernel_hip<128, 16>, grid, block,
                           shared_mem, static_cast<hipStream_t>(params->stream), p->q, p->output,
                           p->kv_cache, p->page_table, p->seq_lens, p->scale, p->num_heads,
                           p->num_kv_heads, p->max_pages_per_seq, p->num_pages_total);
    } else if (p->head_dim == 64 && p->page_size == 16) {
        hipLaunchKernelGGL(flash_hip::flash_attention_decode_kernel_hip<64, 16>, grid, block,
                           shared_mem, static_cast<hipStream_t>(params->stream), p->q, p->output,
                           p->kv_cache, p->page_table, p->seq_lens, p->scale, p->num_heads,
                           p->num_kv_heads, p->max_pages_per_seq, p->num_pages_total);
    }
}

void launch_mlp_swiglu_fp16(void** args, const KernelLaunchParams* params) {
    MLPParams* p = static_cast<MLPParams*>(args[0]);

    const int batch_seq = p->batch_size * p->seq_len;

    {
        dim3 grid((batch_seq * p->intermediate_dim + 255) / 256);
        dim3 block(256);

        hipLaunchKernelGGL(flash_hip::swiglu_mlp_kernel_hip, grid, block, 0,
                           static_cast<hipStream_t>(params->stream), p->input, p->gate_weight,
                           p->up_weight, p->down_weight, p->output, p->workspace, batch_seq,
                           p->hidden_dim, p->intermediate_dim);
    }

    {
        dim3 grid((batch_seq * p->hidden_dim + 255) / 256);
        dim3 block(256);

        hipLaunchKernelGGL(flash_hip::mlp_down_proj_kernel_hip, grid, block, 0,
                           static_cast<hipStream_t>(params->stream), p->workspace, p->down_weight,
                           p->output, batch_seq, p->hidden_dim, p->intermediate_dim);
    }
}

void launch_lm_head_fp16(void** args, const KernelLaunchParams* params) {
    LMHeadParams* p = static_cast<LMHeadParams*>(args[0]);

    dim3 grid((p->vocab_size + 255) / 256, p->batch_size);
    dim3 block(256);

    hipLaunchKernelGGL(lm_head_kernel_fp16_hip, grid, block, 0,
                       static_cast<hipStream_t>(params->stream), p->input, p->weight, p->logits,
                       p->batch_size, p->hidden_dim, p->vocab_size);
}

void launch_sample_greedy(void** args, const KernelLaunchParams* params) {
    SampleParams* p = static_cast<SampleParams*>(args[0]);

    dim3 grid(p->batch_size);
    dim3 block(256);
    size_t shared_mem = 256 * (sizeof(float) + sizeof(uint32_t));

    hipLaunchKernelGGL(sample_greedy_kernel_hip, grid, block, shared_mem,
                       static_cast<hipStream_t>(params->stream), p->logits, p->output_tokens,
                       p->output_logprobs, p->vocab_size);
}

void launch_sample_topk(void** args, const KernelLaunchParams* params) {
    SampleParams* p = static_cast<SampleParams*>(args[0]);

    dim3 grid(p->batch_size);
    dim3 block(256);
    size_t shared_mem = p->top_k * (sizeof(float) + sizeof(uint32_t)) + p->top_k * sizeof(float);

    hipLaunchKernelGGL(sample_topk_kernel_hip, grid, block, shared_mem,
                       static_cast<hipStream_t>(params->stream), p->logits, p->output_tokens,
                       p->output_logprobs, p->temperature, p->top_k, p->vocab_size, p->seed);
}

void launch_sample_topp(void** args, const KernelLaunchParams* params) {
    SampleParams* p = static_cast<SampleParams*>(args[0]);

    dim3 grid(p->batch_size);
    dim3 block(1);

    hipLaunchKernelGGL(sample_topp_kernel_hip, grid, block, 0,
                       static_cast<hipStream_t>(params->stream), p->logits, p->output_tokens,
                       p->output_logprobs, p->temperature, p->top_p, p->vocab_size, p->seed);
}

// ============================================================================
// Kernel Registry
// ============================================================================

class HipKernelRegistry : public KernelRegistry {
public:
    HipKernelRegistry() { register_builtin_kernels(); }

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
            desc.dtype_mask = 1;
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
    return std::make_unique<HipKernelRegistry>();
}

}  // namespace gpuabi
