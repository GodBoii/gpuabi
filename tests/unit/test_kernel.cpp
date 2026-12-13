#include <gtest/gtest.h>

#include "gpuabi/kernel.h"

using namespace gpuabi;

class KernelRegistryTest : public ::testing::Test {
protected:
    void SetUp() override {
        registry_ = create_kernel_registry();
        ASSERT_NE(registry_, nullptr);
    }

    std::unique_ptr<KernelRegistry> registry_;
};

TEST_F(KernelRegistryTest, CreateRegistry) {
    EXPECT_NE(registry_, nullptr);
    // Mock registry comes pre-populated with some kernels
    EXPECT_GT(registry_->get_kernel_count(), 0);
}

TEST_F(KernelRegistryTest, GetKernel) {
    const KernelDesc* desc = registry_->get_kernel(KernelId::EMBED_FP16);
    EXPECT_NE(desc, nullptr);
    EXPECT_EQ(desc->kernel_id, static_cast<uint32_t>(KernelId::EMBED_FP16));
}

TEST_F(KernelRegistryTest, GetKernelFunc) {
    KernelFunc func = registry_->get_kernel_func(KernelId::EMBED_FP16);
    EXPECT_NE(func, nullptr);
}

TEST_F(KernelRegistryTest, GetNonexistentKernel) {
    const KernelDesc* desc = registry_->get_kernel(static_cast<KernelId>(9999));
    EXPECT_EQ(desc, nullptr);
}

TEST_F(KernelRegistryTest, GetNonexistentKernelFunc) {
    KernelFunc func = registry_->get_kernel_func(static_cast<KernelId>(9999));
    EXPECT_EQ(func, nullptr);
}

TEST_F(KernelRegistryTest, RegisteredKernelAbiVersion) {
    const KernelDesc* desc = registry_->get_kernel(KernelId::RMSNORM_FP16);
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->abi_major, 1);
    EXPECT_EQ(desc->abi_minor, 0);
}

TEST_F(KernelRegistryTest, AttentionKernels) {
    const KernelDesc* prefill = registry_->get_kernel(KernelId::ATTN_PREFILL_FP16);
    const KernelDesc* decode = registry_->get_kernel(KernelId::ATTN_DECODE_FP16);

    EXPECT_NE(prefill, nullptr);
    EXPECT_NE(decode, nullptr);
}

TEST_F(KernelRegistryTest, MLPKernel) {
    const KernelDesc* mlp = registry_->get_kernel(KernelId::MLP_SWIGLU_FP16);
    EXPECT_NE(mlp, nullptr);
}

TEST_F(KernelRegistryTest, SamplingKernel) {
    const KernelDesc* sample = registry_->get_kernel(KernelId::SAMPLE_GREEDY);
    EXPECT_NE(sample, nullptr);
}
