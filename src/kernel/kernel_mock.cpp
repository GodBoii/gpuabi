#include <memory>
#include <unordered_map>

#include "gpuabi/kernel.h"

namespace gpuabi {

// Mock kernel registry implementation

class MockKernelRegistry : public KernelRegistry {
public:
    MockKernelRegistry() = default;
    ~MockKernelRegistry() override = default;

    bool register_kernel(KernelId id, const KernelDesc& desc, KernelFunc func) override {
        auto id_val = static_cast<uint32_t>(id);

        if (kernels_.count(id_val)) {
            return false;  // Already registered
        }

        KernelEntry entry;
        entry.desc = desc;
        entry.func = func;
        kernels_[id_val] = entry;

        return true;
    }

    const KernelDesc* get_kernel(KernelId id) const override {
        auto id_val = static_cast<uint32_t>(id);
        auto it = kernels_.find(id_val);
        if (it == kernels_.end()) {
            return nullptr;
        }
        return &it->second.desc;
    }

    KernelFunc get_kernel_func(KernelId id) const override {
        auto id_val = static_cast<uint32_t>(id);
        auto it = kernels_.find(id_val);
        if (it == kernels_.end()) {
            return nullptr;
        }
        return it->second.func;
    }

    size_t get_kernel_count() const override { return kernels_.size(); }

private:
    struct KernelEntry {
        KernelDesc desc;
        KernelFunc func;
    };

    std::unordered_map<uint32_t, KernelEntry> kernels_;
};

// Mock kernel implementations (no-ops for testing)

static void mock_embed_kernel(void** /*args*/, const KernelLaunchParams* /*params*/) {
    // No-op for mock
}

static void mock_rmsnorm_kernel(void** /*args*/, const KernelLaunchParams* /*params*/) {
    // No-op for mock
}

static void mock_attention_kernel(void** /*args*/, const KernelLaunchParams* /*params*/) {
    // No-op for mock
}

static void mock_mlp_kernel(void** /*args*/, const KernelLaunchParams* /*params*/) {
    // No-op for mock
}

static void mock_lm_head_kernel(void** /*args*/, const KernelLaunchParams* /*params*/) {
    // No-op for mock
}

static void mock_sample_kernel(void** /*args*/, const KernelLaunchParams* /*params*/) {
    // No-op for mock
}

std::unique_ptr<KernelRegistry> create_kernel_registry() {
    auto registry = std::make_unique<MockKernelRegistry>();

    // Register mock kernels
    KernelDesc embed_desc = {};
    embed_desc.kernel_id = static_cast<uint32_t>(KernelId::EMBED_FP16);
    embed_desc.abi_major = 1;
    embed_desc.abi_minor = 0;
    embed_desc.num_args = 4;
    registry->register_kernel(KernelId::EMBED_FP16, embed_desc, mock_embed_kernel);

    KernelDesc rmsnorm_desc = {};
    rmsnorm_desc.kernel_id = static_cast<uint32_t>(KernelId::RMSNORM_FP16);
    rmsnorm_desc.abi_major = 1;
    rmsnorm_desc.abi_minor = 0;
    rmsnorm_desc.num_args = 5;
    registry->register_kernel(KernelId::RMSNORM_FP16, rmsnorm_desc, mock_rmsnorm_kernel);

    KernelDesc attn_prefill_desc = {};
    attn_prefill_desc.kernel_id = static_cast<uint32_t>(KernelId::ATTN_PREFILL_FP16);
    attn_prefill_desc.abi_major = 1;
    attn_prefill_desc.abi_minor = 0;
    attn_prefill_desc.num_args = 8;
    registry->register_kernel(KernelId::ATTN_PREFILL_FP16, attn_prefill_desc,
                              mock_attention_kernel);

    KernelDesc attn_decode_desc = {};
    attn_decode_desc.kernel_id = static_cast<uint32_t>(KernelId::ATTN_DECODE_FP16);
    attn_decode_desc.abi_major = 1;
    attn_decode_desc.abi_minor = 0;
    attn_decode_desc.num_args = 8;
    registry->register_kernel(KernelId::ATTN_DECODE_FP16, attn_decode_desc, mock_attention_kernel);

    KernelDesc mlp_desc = {};
    mlp_desc.kernel_id = static_cast<uint32_t>(KernelId::MLP_SWIGLU_FP16);
    mlp_desc.abi_major = 1;
    mlp_desc.abi_minor = 0;
    mlp_desc.num_args = 6;
    registry->register_kernel(KernelId::MLP_SWIGLU_FP16, mlp_desc, mock_mlp_kernel);

    KernelDesc lm_head_desc = {};
    lm_head_desc.kernel_id = static_cast<uint32_t>(KernelId::LM_HEAD_FP16);
    lm_head_desc.abi_major = 1;
    lm_head_desc.abi_minor = 0;
    lm_head_desc.num_args = 4;
    registry->register_kernel(KernelId::LM_HEAD_FP16, lm_head_desc, mock_lm_head_kernel);

    KernelDesc sample_desc = {};
    sample_desc.kernel_id = static_cast<uint32_t>(KernelId::SAMPLE_GREEDY);
    sample_desc.abi_major = 1;
    sample_desc.abi_minor = 0;
    sample_desc.num_args = 3;
    registry->register_kernel(KernelId::SAMPLE_GREEDY, sample_desc, mock_sample_kernel);

    return registry;
}

}  // namespace gpuabi
