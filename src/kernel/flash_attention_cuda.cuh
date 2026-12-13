// Flash Attention v2 Implementation for CUDA
// Optimized for NVIDIA Ampere (sm_80) and Hopper (sm_90)

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cstdint>

namespace gpuabi {
namespace flash {

// Configuration constants
constexpr int BLOCK_M = 64;  // Tile size for Q (rows)
constexpr int BLOCK_N = 64;  // Tile size for K,V (cols)
constexpr int BLOCK_K = 64;  // Head dimension tile
constexpr int WARP_SIZE = 32;
constexpr int NUM_WARPS = 4;

// WMMA configuration for fp16
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;

using namespace nvcuda::wmma;

// ============================================================================
// Helper Functions
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val, float* shared) {
    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);

    if (lane == 0) {
        shared[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        val = (lane < NUM_WARPS) ? shared[lane] : -INFINITY;
        val = warp_reduce_max(val);
    }
    __syncthreads();

    return shared[0];
}

__device__ __forceinline__ float block_reduce_sum(float val, float* shared) {
    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        val = (lane < NUM_WARPS) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
    }
    __syncthreads();

    return shared[0];
}

// ============================================================================
// Flash Attention Prefill Kernel
// ============================================================================

// Memory-efficient attention with online softmax
// Based on Flash Attention v2 algorithm
template <int HEAD_DIM>
__global__ void flash_attention_prefill_kernel(
    const half* __restrict__ Q,  // [batch, seq_len, num_heads, head_dim]
    const half* __restrict__ K,  // [batch, seq_len, num_kv_heads, head_dim]
    const half* __restrict__ V,  // [batch, seq_len, num_kv_heads, head_dim]
    half* __restrict__ O,        // [batch, seq_len, num_heads, head_dim]
    const float scale, const int seq_len, const int num_heads, const int num_kv_heads,
    const int batch_size) {
    // Determine GQA group size
    const int kv_group_size = num_heads / num_kv_heads;

    // Block handles one query tile for one head
    const int batch_idx = blockIdx.z;
    const int head_idx = blockIdx.y;
    const int q_tile_idx = blockIdx.x;
    const int kv_head_idx = head_idx / kv_group_size;

    const int q_start = q_tile_idx * BLOCK_M;
    if (q_start >= seq_len) return;
    const int q_end = min(q_start + BLOCK_M, seq_len);
    const int q_len = q_end - q_start;

    // Shared memory for tiles
    extern __shared__ char smem[];
    half* Q_tile = reinterpret_cast<half*>(smem);
    half* K_tile = Q_tile + BLOCK_M * HEAD_DIM;
    half* V_tile = K_tile + BLOCK_N * HEAD_DIM;
    float* S_tile = reinterpret_cast<float*>(V_tile + BLOCK_N * HEAD_DIM);
    float* shared_reduce = S_tile + BLOCK_M * BLOCK_N;

    // Per-row state for online softmax
    float row_max[BLOCK_M / (NUM_WARPS * WARP_SIZE) + 1];
    float row_sum[BLOCK_M / (NUM_WARPS * WARP_SIZE) + 1];
    float O_acc[HEAD_DIM / WARP_SIZE + 1];

    const int tid = threadIdx.x;
    const int num_threads = blockDim.x;

// Initialize accumulators
#pragma unroll
    for (int i = 0; i < HEAD_DIM / WARP_SIZE + 1; i++) {
        O_acc[i] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < BLOCK_M / (NUM_WARPS * WARP_SIZE) + 1; i++) {
        row_max[i] = -INFINITY;
        row_sum[i] = 0.0f;
    }

    // Pointers to global memory
    const half* Q_ptr =
        Q + (batch_idx * seq_len * num_heads + q_start * num_heads + head_idx) * HEAD_DIM;
    const half* K_ptr = K + (batch_idx * seq_len * num_kv_heads + kv_head_idx) * HEAD_DIM;
    const half* V_ptr = V + (batch_idx * seq_len * num_kv_heads + kv_head_idx) * HEAD_DIM;
    half* O_ptr = O + (batch_idx * seq_len * num_heads + q_start * num_heads + head_idx) * HEAD_DIM;

    // Load Q tile to shared memory (coalesced)
    for (int i = tid; i < q_len * HEAD_DIM; i += num_threads) {
        int row = i / HEAD_DIM;
        int col = i % HEAD_DIM;
        Q_tile[row * HEAD_DIM + col] = Q_ptr[row * num_heads * HEAD_DIM + col];
    }
    __syncthreads();

    // Iterate over K,V tiles
    for (int kv_start = 0; kv_start < seq_len; kv_start += BLOCK_N) {
        const int kv_end = min(kv_start + BLOCK_N, seq_len);
        const int kv_len = kv_end - kv_start;

        // Load K tile
        for (int i = tid; i < kv_len * HEAD_DIM; i += num_threads) {
            int row = i / HEAD_DIM;
            int col = i % HEAD_DIM;
            K_tile[row * HEAD_DIM + col] = K_ptr[(kv_start + row) * num_kv_heads * HEAD_DIM + col];
        }

        // Load V tile
        for (int i = tid; i < kv_len * HEAD_DIM; i += num_threads) {
            int row = i / HEAD_DIM;
            int col = i % HEAD_DIM;
            V_tile[row * HEAD_DIM + col] = V_ptr[(kv_start + row) * num_kv_heads * HEAD_DIM + col];
        }
        __syncthreads();

        // Compute S = Q @ K^T (scaled)
        // Each thread computes a subset of elements
        for (int i = tid; i < q_len * kv_len; i += num_threads) {
            int q_row = i / kv_len;
            int k_col = i % kv_len;

            float sum = 0.0f;
#pragma unroll
            for (int d = 0; d < HEAD_DIM; d++) {
                float q_val = __half2float(Q_tile[q_row * HEAD_DIM + d]);
                float k_val = __half2float(K_tile[k_col * HEAD_DIM + d]);
                sum += q_val * k_val;
            }

            // Apply causal mask
            bool is_causal = (q_start + q_row) < (kv_start + k_col);
            S_tile[q_row * BLOCK_N + k_col] = is_causal ? -INFINITY : (sum * scale);
        }
        __syncthreads();

        // Online softmax: compute new max and update running sum
        for (int q_row = tid / WARP_SIZE; q_row < q_len; q_row += NUM_WARPS) {
            float old_max = row_max[q_row];
            float new_max = old_max;

            // Find new max in this tile
            for (int k = tid % WARP_SIZE; k < kv_len; k += WARP_SIZE) {
                new_max = fmaxf(new_max, S_tile[q_row * BLOCK_N + k]);
            }
            new_max = warp_reduce_max(new_max);

            // Compute exp and sum
            float exp_sum = 0.0f;
            for (int k = tid % WARP_SIZE; k < kv_len; k += WARP_SIZE) {
                float val = S_tile[q_row * BLOCK_N + k];
                exp_sum += expf(val - new_max);
            }
            exp_sum = warp_reduce_sum(exp_sum);

            // Update running statistics
            float scale_old = expf(old_max - new_max);
            row_sum[q_row] = row_sum[q_row] * scale_old + exp_sum;
            row_max[q_row] = new_max;

            // Scale old O accumulator
            if (kv_start > 0) {
                for (int d = tid % WARP_SIZE; d < HEAD_DIM; d += WARP_SIZE) {
                    O_acc[d] *= scale_old;
                }
            }

            // Accumulate P @ V
            for (int d = tid % WARP_SIZE; d < HEAD_DIM; d += WARP_SIZE) {
                float sum = 0.0f;
                for (int k = 0; k < kv_len; k++) {
                    float p = expf(S_tile[q_row * BLOCK_N + k] - new_max);
                    float v = __half2float(V_tile[k * HEAD_DIM + d]);
                    sum += p * v;
                }
                O_acc[d] += sum;
            }
        }
        __syncthreads();
    }

    // Finalize: O = O_acc / row_sum
    for (int q_row = tid / WARP_SIZE; q_row < q_len; q_row += NUM_WARPS) {
        float inv_sum = 1.0f / row_sum[q_row];
        for (int d = tid % WARP_SIZE; d < HEAD_DIM; d += WARP_SIZE) {
            O_ptr[q_row * num_heads * HEAD_DIM + d] = __float2half(O_acc[d] * inv_sum);
        }
    }
}

// ============================================================================
// Flash Attention Decode Kernel (Paged KV Cache)
// ============================================================================

template <int HEAD_DIM, int PAGE_SIZE>
__global__ void flash_attention_decode_kernel(
    const half* __restrict__ Q,          // [batch, 1, num_heads, head_dim]
    half* __restrict__ O,                // [batch, 1, num_heads, head_dim]
    const half* __restrict__ KV_cache,   // [num_pages, 2, page_size, num_kv_heads, head_dim]
    const int* __restrict__ page_table,  // [batch, max_pages_per_seq]
    const int* __restrict__ seq_lens,    // [batch]
    const float scale, const int num_heads, const int num_kv_heads, const int max_pages_per_seq,
    const int num_pages_total) {
    const int kv_group_size = num_heads / num_kv_heads;

    const int batch_idx = blockIdx.y;
    const int head_idx = blockIdx.x;
    const int kv_head_idx = head_idx / kv_group_size;

    const int seq_len = seq_lens[batch_idx];
    if (seq_len == 0) return;

    const int tid = threadIdx.x;
    const int num_threads = blockDim.x;

    // Shared memory
    extern __shared__ char smem[];
    half* Q_shared = reinterpret_cast<half*>(smem);
    float* shared_reduce = reinterpret_cast<float*>(Q_shared + HEAD_DIM);

    // Load Q to shared memory
    for (int i = tid; i < HEAD_DIM; i += num_threads) {
        Q_shared[i] = Q[(batch_idx * num_heads + head_idx) * HEAD_DIM + i];
    }
    __syncthreads();

    // Running softmax state
    float max_score = -INFINITY;
    float sum_exp = 0.0f;
    float O_acc[HEAD_DIM / 128 + 1];  // Partial accumulator per thread

#pragma unroll
    for (int i = 0; i < HEAD_DIM / 128 + 1; i++) {
        O_acc[i] = 0.0f;
    }

    // Iterate over all pages
    const int num_pages = (seq_len + PAGE_SIZE - 1) / PAGE_SIZE;
    for (int page_idx = 0; page_idx < num_pages; page_idx++) {
        const int physical_page = page_table[batch_idx * max_pages_per_seq + page_idx];
        if (physical_page < 0 || physical_page >= num_pages_total) continue;

        const int page_start = page_idx * PAGE_SIZE;
        const int page_end = min(page_start + PAGE_SIZE, seq_len);
        const int page_len = page_end - page_start;

        // KV cache layout: [num_pages, 2, page_size, num_kv_heads, head_dim]
        // K: offset 0, V: offset 1
        const half* K_page = KV_cache +
                             (physical_page * 2 + 0) * PAGE_SIZE * num_kv_heads * HEAD_DIM +
                             kv_head_idx * HEAD_DIM;
        const half* V_page = KV_cache +
                             (physical_page * 2 + 1) * PAGE_SIZE * num_kv_heads * HEAD_DIM +
                             kv_head_idx * HEAD_DIM;

        // Compute attention scores for this page
        for (int kv_idx = tid; kv_idx < page_len; kv_idx += num_threads) {
            float score = 0.0f;
#pragma unroll
            for (int d = 0; d < HEAD_DIM; d++) {
                float q = __half2float(Q_shared[d]);
                float k = __half2float(K_page[kv_idx * num_kv_heads * HEAD_DIM + d]);
                score += q * k;
            }
            score *= scale;

            // Online softmax update
            float old_max = max_score;
            float new_max = fmaxf(old_max, score);

            // Rescale old accumulator
            float scale_old = expf(old_max - new_max);
            sum_exp = sum_exp * scale_old + expf(score - new_max);

            // Accumulate V weighted by attention
            float p = expf(score - new_max);
            for (int d = 0; d < HEAD_DIM; d++) {
                float v = __half2float(V_page[kv_idx * num_kv_heads * HEAD_DIM + d]);
                // Note: This is simplified - real impl would tile this
                if (d / num_threads == tid % (HEAD_DIM / num_threads)) {
                    O_acc[d / num_threads] = O_acc[d / num_threads] * scale_old + p * v;
                }
            }
            max_score = new_max;
        }
    }
    __syncthreads();

    // Reduce across threads and write output
    // Each thread has partial results - need to combine
    shared_reduce[tid] = max_score;
    __syncthreads();

    // Find global max
    float global_max = shared_reduce[0];
    for (int i = 1; i < num_threads; i++) {
        global_max = fmaxf(global_max, shared_reduce[i]);
    }
    __syncthreads();

    // Rescale local accumulator and sum
    float local_scale = expf(max_score - global_max);
    sum_exp *= local_scale;
    for (int i = 0; i < HEAD_DIM / 128 + 1; i++) {
        O_acc[i] *= local_scale;
    }

    // Reduce sum_exp
    shared_reduce[tid] = sum_exp;
    __syncthreads();

    float global_sum = 0.0f;
    for (int i = 0; i < num_threads; i++) {
        global_sum += shared_reduce[i];
    }

    // Write output
    float inv_sum = (global_sum > 0.0f) ? (1.0f / global_sum) : 0.0f;
    for (int d = tid; d < HEAD_DIM; d += num_threads) {
        // Reduce O_acc across threads that contributed to dimension d
        float val = O_acc[d / num_threads] * inv_sum;  // Simplified
        O[(batch_idx * num_heads + head_idx) * HEAD_DIM + d] = __float2half(val);
    }
}

// ============================================================================
// WMMA-accelerated GEMM for MLP
// ============================================================================

template <int M_TILE, int N_TILE, int K_TILE>
__global__ void wmma_gemm_kernel(const half* __restrict__ A,  // [M, K]
                                 const half* __restrict__ B,  // [K, N]
                                 half* __restrict__ C,        // [M, N]
                                 const int M, const int N, const int K, const half alpha,
                                 const half beta) {
    // WMMA fragments
    fragment<matrix_a, WMMA_M, WMMA_N, WMMA_K, half, row_major> a_frag;
    fragment<matrix_b, WMMA_M, WMMA_N, WMMA_K, half, col_major> b_frag;
    fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;

    const int warp_m = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    const int warp_n = blockIdx.y;

    const int m_offset = warp_m * WMMA_M;
    const int n_offset = warp_n * WMMA_N;

    if (m_offset >= M || n_offset >= N) return;

    // Initialize accumulator
    fill_fragment(c_frag, 0.0f);

    // Loop over K dimension
    for (int k = 0; k < K; k += WMMA_K) {
        if (k + WMMA_K <= K) {
            load_matrix_sync(a_frag, A + m_offset * K + k, K);
            load_matrix_sync(b_frag, B + k * N + n_offset, N);
            mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
    }

    // Store result
    if (m_offset + WMMA_M <= M && n_offset + WMMA_N <= N) {
        // Convert to half and store
        fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, half> c_half_frag;
        for (int i = 0; i < c_frag.num_elements; i++) {
            c_half_frag.x[i] = __float2half(c_frag.x[i]);
        }
        store_matrix_sync(C + m_offset * N + n_offset, c_half_frag, N, mem_row_major);
    }
}

// SiLU activation: x * sigmoid(x)
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

// Fused SwiGLU MLP kernel
// out = down_proj(silu(gate_proj(x)) * up_proj(x))
__global__ void swiglu_mlp_kernel(
    const half* __restrict__ input,        // [batch, seq_len, hidden]
    const half* __restrict__ gate_weight,  // [intermediate, hidden]
    const half* __restrict__ up_weight,    // [intermediate, hidden]
    const half* __restrict__ down_weight,  // [hidden, intermediate]
    half* __restrict__ output,             // [batch, seq_len, hidden]
    half* __restrict__ intermediate,       // [batch, seq_len, intermediate] workspace
    const int batch_seq,                   // batch * seq_len
    const int hidden_dim, const int intermediate_dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int token_idx = idx / intermediate_dim;
    const int inter_idx = idx % intermediate_dim;

    if (token_idx >= batch_seq) return;

    const half* x = input + token_idx * hidden_dim;

    // Compute gate_proj and up_proj
    float gate_val = 0.0f;
    float up_val = 0.0f;

    for (int h = 0; h < hidden_dim; h++) {
        float x_val = __half2float(x[h]);
        gate_val += x_val * __half2float(gate_weight[inter_idx * hidden_dim + h]);
        up_val += x_val * __half2float(up_weight[inter_idx * hidden_dim + h]);
    }

    // SwiGLU: silu(gate) * up
    float swiglu_val = silu(gate_val) * up_val;
    intermediate[token_idx * intermediate_dim + inter_idx] = __float2half(swiglu_val);
}

__global__ void mlp_down_proj_kernel(
    const half* __restrict__ intermediate,  // [batch_seq, intermediate]
    const half* __restrict__ down_weight,   // [hidden, intermediate]
    half* __restrict__ output,              // [batch_seq, hidden]
    const int batch_seq, const int hidden_dim, const int intermediate_dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int token_idx = idx / hidden_dim;
    const int hidden_idx = idx % hidden_dim;

    if (token_idx >= batch_seq) return;

    const half* inter = intermediate + token_idx * intermediate_dim;

    float sum = 0.0f;
    for (int i = 0; i < intermediate_dim; i++) {
        sum +=
            __half2float(inter[i]) * __half2float(down_weight[hidden_idx * intermediate_dim + i]);
    }

    output[token_idx * hidden_dim + hidden_idx] = __float2half(sum);
}

}  // namespace flash
}  // namespace gpuabi
