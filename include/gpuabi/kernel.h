#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace gpuabi {

// Kernel IDs (stable across vendors)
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

// Launch type
enum class LaunchType : uint32_t {
    GRID_BLOCK = 0,
    COOPERATIVE = 1,
};

#pragma pack(push, 1)

struct KernelDesc {
    uint32_t kernel_id;
    uint16_t abi_major;
    uint16_t abi_minor;
    uint32_t flags;
    uint32_t num_args;
    uint32_t workspace_bytes;
    uint32_t launch_type;
    uint32_t dtype_mask;
};

struct KernelLaunchParams {
    uint32_t grid_x, grid_y, grid_z;
    uint32_t block_x, block_y, block_z;
    uint32_t shared_mem_bytes;
    void* stream;
};

#pragma pack(pop)

// Kernel function pointer type
using KernelFunc = void (*)(void** args, const KernelLaunchParams* params);

// Kernel registry
class KernelRegistry {
public:
    virtual ~KernelRegistry() = default;

    virtual bool register_kernel(KernelId id, const KernelDesc& desc, KernelFunc func) = 0;
    virtual const KernelDesc* get_kernel(KernelId id) const = 0;
    virtual KernelFunc get_kernel_func(KernelId id) const = 0;
    virtual size_t get_kernel_count() const = 0;
};

// Factory function (implemented per backend)
std::unique_ptr<KernelRegistry> create_kernel_registry();

}  // namespace gpuabi
