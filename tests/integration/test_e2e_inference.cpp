#include <gtest/gtest.h>

#include <chrono>
#include <cstring>
#include <fstream>
#include <thread>
#include <vector>

#include "gpuabi/abi.h"
#include "gpuabi/adapter.h"
#include "gpuabi/kernel.h"
#include "gpuabi/memory.h"
#include "gpuabi/runtime.h"
#include "gpuabi/scheduler.h"

using namespace gpuabi;

// ============================================================================
// End-to-End Inference Test
// Tests the complete inference pipeline with mock or real weights
// ============================================================================

class EndToEndInferenceTest : public ::testing::Test {
protected:
    void SetUp() override {
        runtime_ = create_runtime();
        ASSERT_NE(runtime_, nullptr);

        RuntimeConfig config = {};
        config.abi_major = ABI_MAJOR;
        config.abi_minor = ABI_MINOR;
        config.max_batch_size = 8;
        config.max_seq_len = 2048;
        config.max_requests = 32;
        config.kv_cache_pages = 256;

        Status status = runtime_->initialize(config);
        ASSERT_EQ(status, Status::OK);
    }

    void TearDown() override {
        if (runtime_) {
            runtime_->stop();
        }
    }

    std::unique_ptr<Runtime> runtime_;
};

// Test basic inference pipeline
TEST_F(EndToEndInferenceTest, BasicInference) {
    runtime_->start();

    // Submit a simple request
    RequestDesc request = {};
    request.model_id = 0;
    request.shape_class_id = 0;
    request.max_new_tokens = 5;
    request.temperature = 1.0f;
    request.top_p = 0.9f;
    request.top_k = 50;
    request.flags = 0;

    uint64_t request_id = 0;
    Status status = runtime_->enqueue_request(request, &request_id);
    EXPECT_EQ(status, Status::OK);
    EXPECT_GT(request_id, 0);

    // Wait for completion
    bool completed = false;
    CompletionDesc completion = {};

    for (int i = 0; i < 100 && !completed; i++) {
        bool has_completion = false;
        runtime_->poll_completion(&completion, &has_completion);
        if (has_completion && completion.request_id == request_id) {
            completed = true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    EXPECT_TRUE(completed) << "Inference did not complete within timeout";
    EXPECT_EQ(completion.status, static_cast<uint32_t>(Status::OK));
    EXPECT_GE(completion.tokens_generated, 1);
}

// Test streaming inference
TEST_F(EndToEndInferenceTest, StreamingInference) {
    runtime_->start();

    RequestDesc request = {};
    request.model_id = 0;
    request.shape_class_id = 0;
    request.max_new_tokens = 10;
    request.temperature = 1.0f;
    request.top_p = 0.9f;
    request.flags = REQUEST_FLAG_STREAMING;

    uint64_t request_id = 0;
    runtime_->enqueue_request(request, &request_id);

    // Collect streaming tokens
    std::vector<uint32_t> streamed_tokens;
    bool completed = false;

    for (int i = 0; i < 200 && !completed; i++) {
        StreamingCompletionDesc streaming = {};
        bool has_token = false;
        runtime_->poll_streaming(&streaming, &has_token);

        if (has_token && streaming.request_id == request_id) {
            if (streaming.flags & STREAM_FLAG_FINAL) {
                completed = true;
            } else {
                streamed_tokens.push_back(streaming.token_id);
            }
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    EXPECT_TRUE(completed) << "Streaming inference did not complete";
    EXPECT_GE(streamed_tokens.size(), 1) << "Expected at least 1 streamed token";
}

// Test batched inference
TEST_F(EndToEndInferenceTest, BatchedInference) {
    runtime_->start();

    const int num_requests = 4;
    std::vector<uint64_t> request_ids;

    // Submit multiple requests
    for (int i = 0; i < num_requests; i++) {
        RequestDesc request = {};
        request.model_id = 0;
        request.max_new_tokens = 3;
        request.temperature = 1.0f + 0.1f * i;  // Slight variation

        uint64_t request_id = 0;
        Status status = runtime_->enqueue_request(request, &request_id);
        EXPECT_EQ(status, Status::OK);
        request_ids.push_back(request_id);
    }

    // Wait for all completions
    std::set<uint64_t> completed_ids;
    for (int i = 0; i < 300 && completed_ids.size() < num_requests; i++) {
        CompletionDesc completion = {};
        bool has_completion = false;
        runtime_->poll_completion(&completion, &has_completion);
        if (has_completion) {
            completed_ids.insert(completion.request_id);
            EXPECT_EQ(completion.status, static_cast<uint32_t>(Status::OK));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    EXPECT_EQ(completed_ids.size(), num_requests) << "Not all batched requests completed";
}

// Test inference with early cancellation
TEST_F(EndToEndInferenceTest, CancelledInference) {
    runtime_->start();

    RequestDesc request = {};
    request.model_id = 0;
    request.max_new_tokens = 100;  // Long request

    uint64_t request_id = 0;
    runtime_->enqueue_request(request, &request_id);

    // Wait a bit then cancel
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    Status cancel_status = runtime_->cancel_request(request_id);
    EXPECT_EQ(cancel_status, Status::OK);

    // Check that completion shows cancelled
    bool got_completion = false;
    for (int i = 0; i < 100 && !got_completion; i++) {
        CompletionDesc completion = {};
        bool has_completion = false;
        runtime_->poll_completion(&completion, &has_completion);
        if (has_completion && completion.request_id == request_id) {
            got_completion = true;
            EXPECT_EQ(completion.status, static_cast<uint32_t>(Status::CANCELLED));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    EXPECT_TRUE(got_completion) << "Did not receive cancellation completion";

    StreamingCompletionDesc token = {};
    bool has_token = false;
    ASSERT_EQ(runtime_->poll_streaming(&token, &has_token), Status::OK);
    EXPECT_FALSE(has_token);
}

TEST_F(EndToEndInferenceTest, CancelledStreamingInference) {
    ASSERT_EQ(runtime_->start(), Status::OK);

    RequestDesc request = {};
    request.max_new_tokens = 1000;
    request.flags = REQUEST_FLAG_STREAMING;
    uint64_t request_id = 0;
    ASSERT_EQ(runtime_->enqueue_request(request, &request_id), Status::OK);

    uint32_t tokens = 0;
    bool saw_final = false;
    bool saw_completion = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < deadline) {
        if (!saw_completion) {
            CompletionDesc completion = {};
            ASSERT_EQ(runtime_->poll_completion(&completion, &saw_completion), Status::OK);
            if (saw_completion) {
                EXPECT_EQ(completion.request_id, request_id);
                EXPECT_EQ(completion.status, static_cast<uint32_t>(Status::CANCELLED));
            }
        }

        StreamingCompletionDesc token = {};
        bool has_token = false;
        ASSERT_EQ(runtime_->poll_streaming(&token, &has_token), Status::OK);
        if (!has_token) {
            if (saw_final && saw_completion) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }

        ASSERT_FALSE(saw_final) << "Received another stream entry after FINAL";
        ASSERT_EQ(token.request_id, request_id);
        EXPECT_EQ(token.token_index, tokens);
        if (token.flags & STREAM_FLAG_FINAL) {
            EXPECT_EQ(token.flags, STREAM_FLAG_FINAL);
            EXPECT_EQ(token.status, STREAM_STATUS_CANCELLED);
            saw_final = true;
        } else {
            ASSERT_EQ(token.status, STREAM_STATUS_STREAMING);
            if (++tokens == 1) {
                ASSERT_EQ(runtime_->cancel_request(request_id), Status::OK);
            }
        }
    }
    EXPECT_GT(tokens, 0u);
    EXPECT_TRUE(saw_final) << "Cancelled stream never received FINAL";
    EXPECT_TRUE(saw_completion) << "Missing cancellation completion";
}

// ============================================================================
// Scheduler End-to-End Test
// Tests the scheduler with simulated model execution
// ============================================================================

class SchedulerE2ETest : public ::testing::Test {
protected:
    void SetUp() override {
        SchedulerConfig config;
        config.max_batch_size = 16;
        config.max_prefill_batch = 4;
        config.max_prefill_tokens = 2048;
        config.max_decode_batch = 32;
        config.max_kv_pages = 512;
        config.kv_page_size = 16;
        config.preemption_enabled = true;
        config.min_evict_pages = 8;

        scheduler_ = std::make_unique<Scheduler>(config);
    }

    std::unique_ptr<Scheduler> scheduler_;
};

// Simulate full inference loop
TEST_F(SchedulerE2ETest, FullInferenceLoop) {
    // Add multiple requests with different prompt lengths
    std::vector<uint64_t> request_ids;
    std::vector<int> prompt_lengths = {10, 25, 50, 100};

    for (int len : prompt_lengths) {
        RequestDesc desc = {};
        desc.max_new_tokens = 20;
        desc.flags = REQUEST_FLAG_STREAMING;
        std::vector<uint32_t> tokens(len, 1);  // Dummy tokens

        uint64_t id = 0;
        Status status = scheduler_->add_request(desc, tokens, &id);
        EXPECT_EQ(status, Status::OK);
        request_ids.push_back(id);
    }

    // Run prefill phase
    int prefill_batches = 0;
    while (true) {
        Batch batch = scheduler_->schedule_batch();
        if (batch.prefill_requests.empty()) break;

        prefill_batches++;
        scheduler_->complete_batch(batch, {});
    }

    EXPECT_GT(prefill_batches, 0) << "Expected at least one prefill batch";

    // Run decode phase until all complete
    int decode_steps = 0;
    int max_steps = 100;
    int completions = 0;

    while (decode_steps < max_steps && completions < request_ids.size()) {
        Batch batch = scheduler_->schedule_batch();
        if (batch.decode_requests.empty()) {
            // Check for completions
            if (scheduler_->has_completions()) {
                auto comps = scheduler_->get_completions();
                completions += comps.size();
            }
            if (completions >= request_ids.size()) break;
            continue;
        }

        // Generate dummy tokens for each decode request
        std::vector<uint32_t> new_tokens;
        for (size_t i = 0; i < batch.decode_requests.size(); i++) {
            new_tokens.push_back(100 + decode_steps);  // Dummy token
        }

        scheduler_->complete_batch(batch, new_tokens);
        decode_steps++;

        // Drain streaming tokens
        while (scheduler_->has_streaming_tokens()) {
            auto tokens = scheduler_->get_streaming_tokens();
        }

        // Check for completions
        if (scheduler_->has_completions()) {
            auto comps = scheduler_->get_completions();
            completions += comps.size();
        }
    }

    EXPECT_EQ(completions, request_ids.size()) << "Not all requests completed";

    // Verify stats
    auto stats = scheduler_->get_stats();
    EXPECT_EQ(stats.requests_completed, request_ids.size());
    EXPECT_EQ(stats.requests_running, 0);
}

// Test memory pressure handling
TEST_F(SchedulerE2ETest, MemoryPressure) {
    // Create scheduler with very limited memory
    SchedulerConfig config;
    config.max_batch_size = 8;
    config.max_prefill_batch = 2;
    config.max_prefill_tokens = 512;
    config.max_decode_batch = 8;
    config.max_kv_pages = 32;  // Very limited
    config.kv_page_size = 16;
    config.preemption_enabled = true;
    config.min_evict_pages = 4;

    Scheduler scheduler(config);

    // Add many requests to trigger memory pressure
    std::vector<uint64_t> request_ids;
    for (int i = 0; i < 10; i++) {
        RequestDesc desc = {};
        desc.max_new_tokens = 30;
        std::vector<uint32_t> tokens(40, 1);  // 40 tokens each

        uint64_t id = 0;
        Status status = scheduler.add_request(desc, tokens, &id);
        if (status == Status::OK) {
            request_ids.push_back(id);
        }
    }

    // Run scheduling - some requests may be evicted
    int iterations = 0;
    int completions = 0;

    while (iterations < 200 && completions < request_ids.size()) {
        Batch batch = scheduler.schedule_batch();

        if (!batch.is_empty()) {
            std::vector<uint32_t> new_tokens;
            for (size_t i = 0; i < batch.decode_requests.size(); i++) {
                new_tokens.push_back(100);
            }
            scheduler.complete_batch(batch, new_tokens);
        }

        if (scheduler.has_completions()) {
            auto comps = scheduler.get_completions();
            completions += comps.size();
        }

        iterations++;
    }

    auto stats = scheduler.get_stats();
    // Under memory pressure, we expect some combination of completions and evictions
    EXPECT_GT(stats.requests_completed + stats.requests_evicted, 0);
}

// ============================================================================
// Model Adapter Integration Test
// ============================================================================

class AdapterE2ETest : public ::testing::Test {
protected:
    void SetUp() override {
        adapter_ = AdapterRegistry::instance().create_adapter("llama");
        ASSERT_NE(adapter_, nullptr);

        Status status = adapter_->load("");
        ASSERT_EQ(status, Status::OK);
    }

    std::unique_ptr<ModelAdapter> adapter_;
};

// Test tokenization round-trip
TEST_F(AdapterE2ETest, TokenizationRoundTrip) {
    std::string text = "Hello, world!";

    std::vector<uint32_t> tokens;
    Status status = adapter_->tokenize(text, &tokens);
    EXPECT_EQ(status, Status::OK);
    EXPECT_GT(tokens.size(), 0);

    // First token should be BOS
    EXPECT_EQ(tokens[0], adapter_->get_bos_token_id());

    // Detokenize (skip BOS)
    std::vector<uint32_t> tokens_no_bos(tokens.begin() + 1, tokens.end());
    std::string decoded;
    status = adapter_->detokenize(tokens_no_bos, &decoded);
    EXPECT_EQ(status, Status::OK);
    // Note: May not be exact match due to tokenization
}

// Test execution plan retrieval
TEST_F(AdapterE2ETest, ExecutionPlan) {
    auto classes = adapter_->get_shape_classes();
    ASSERT_GE(classes.size(), 1);

    const ExecutionPlan* plan = adapter_->get_plan(classes[0].shape_class_id);
    ASSERT_NE(plan, nullptr);

    // Verify plan structure
    EXPECT_GT(plan->num_stages, 0);
    EXPECT_EQ(plan->stages.size(), plan->num_stages);

    // Check stage ordering (typical LLM pattern)
    bool has_embed = false;
    bool has_attention = false;
    bool has_mlp = false;
    bool has_lm_head = false;

    for (const auto& stage : plan->stages) {
        switch (stage.stage_type) {
            case PlanStageType::EMBED:
                has_embed = true;
                break;
            case PlanStageType::ATTENTION_PREFILL:
            case PlanStageType::ATTENTION_DECODE:
                has_attention = true;
                break;
            case PlanStageType::MLP:
                has_mlp = true;
                break;
            case PlanStageType::LM_HEAD:
                has_lm_head = true;
                break;
            default:
                break;
        }
    }

    EXPECT_TRUE(has_embed) << "Plan should have embedding stage";
    EXPECT_TRUE(has_attention) << "Plan should have attention stage";
    EXPECT_TRUE(has_mlp) << "Plan should have MLP stage";
    EXPECT_TRUE(has_lm_head) << "Plan should have LM head stage";
}

// ============================================================================
// Kernel Registry Integration Test
// ============================================================================

TEST(KernelRegistryE2ETest, AllKernelsRegistered) {
    auto registry = create_kernel_registry();
    ASSERT_NE(registry, nullptr);

    // Check that essential kernels are registered
    EXPECT_NE(registry->get_kernel(KernelId::EMBED_FP16), nullptr);
    EXPECT_NE(registry->get_kernel(KernelId::RMSNORM_FP16), nullptr);
    EXPECT_NE(registry->get_kernel(KernelId::ATTN_PREFILL_FP16), nullptr);
    EXPECT_NE(registry->get_kernel(KernelId::ATTN_DECODE_FP16), nullptr);
    EXPECT_NE(registry->get_kernel(KernelId::MLP_SWIGLU_FP16), nullptr);
    EXPECT_NE(registry->get_kernel(KernelId::LM_HEAD_FP16), nullptr);
    EXPECT_NE(registry->get_kernel(KernelId::SAMPLE_GREEDY), nullptr);

    // Check function pointers
    EXPECT_NE(registry->get_kernel_func(KernelId::EMBED_FP16), nullptr);
    EXPECT_NE(registry->get_kernel_func(KernelId::SAMPLE_GREEDY), nullptr);

    // Verify kernel count
    EXPECT_GE(registry->get_kernel_count(), 7);
}

TEST(KernelRegistryE2ETest, KernelDescriptors) {
    auto registry = create_kernel_registry();

    const KernelDesc* embed = registry->get_kernel(KernelId::EMBED_FP16);
    ASSERT_NE(embed, nullptr);
    EXPECT_EQ(embed->kernel_id, static_cast<uint32_t>(KernelId::EMBED_FP16));
    EXPECT_EQ(embed->abi_major, ABI_MAJOR);
    EXPECT_EQ(embed->abi_minor, ABI_MINOR);

    const KernelDesc* attn = registry->get_kernel(KernelId::ATTN_PREFILL_FP16);
    ASSERT_NE(attn, nullptr);
    EXPECT_EQ(attn->kernel_id, static_cast<uint32_t>(KernelId::ATTN_PREFILL_FP16));
}
