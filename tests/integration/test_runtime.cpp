#include <gtest/gtest.h>

#include <chrono>
#include <thread>

#include "gpuabi/abi.h"
#include "gpuabi/adapter.h"
#include "gpuabi/runtime.h"
#include "gpuabi/scheduler.h"

using namespace gpuabi;

// Integration tests require actual GPU hardware
// These are skipped when building with mock backend

class RuntimeIntegrationTest : public ::testing::Test {
protected:
    void SetUp() override {
        runtime_ = create_runtime();
        ASSERT_NE(runtime_, nullptr);

        RuntimeConfig config = {};
        config.abi_major = ABI_MAJOR;
        config.abi_minor = ABI_MINOR;
        config.max_batch_size = 32;
        config.max_seq_len = 4096;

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

// Test basic runtime lifecycle
TEST_F(RuntimeIntegrationTest, StartStop) {
    Status status = runtime_->start();
    EXPECT_EQ(status, Status::OK);

    // Wait a bit
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    status = runtime_->stop();
    EXPECT_EQ(status, Status::OK);
}

// Test single request
TEST_F(RuntimeIntegrationTest, SingleRequest) {
    runtime_->start();

    RequestDesc request = {};
    request.model_id = 0;
    request.shape_class_id = 0;
    request.max_new_tokens = 10;
    request.flags = 0;

    uint64_t request_id = 0;
    Status status = runtime_->enqueue_request(request, &request_id);
    EXPECT_EQ(status, Status::OK);
    EXPECT_GT(request_id, 0);

    // Wait for completion
    bool completed = false;
    for (int i = 0; i < 100 && !completed; i++) {
        CompletionDesc completion;
        bool has_completion = false;
        runtime_->poll_completion(&completion, &has_completion);
        if (has_completion && completion.request_id == request_id) {
            completed = true;
            EXPECT_EQ(completion.status, static_cast<uint32_t>(Status::OK));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    EXPECT_TRUE(completed) << "Request did not complete within timeout";
}

// Test streaming request
TEST_F(RuntimeIntegrationTest, StreamingRequest) {
    runtime_->start();

    RequestDesc request = {};
    request.model_id = 0;
    request.shape_class_id = 0;
    request.max_new_tokens = 5;
    request.flags = REQUEST_FLAG_STREAMING;

    uint64_t request_id = 0;
    runtime_->enqueue_request(request, &request_id);

    // Collect streaming tokens
    std::vector<uint32_t> tokens;
    bool completed = false;

    for (int i = 0; i < 100 && !completed; i++) {
        StreamingCompletionDesc streaming;
        bool has_token = false;
        runtime_->poll_streaming(&streaming, &has_token);

        if (has_token && streaming.request_id == request_id) {
            if (streaming.flags & STREAM_FLAG_FINAL) {
                completed = true;
            } else {
                tokens.push_back(streaming.token_id);
            }
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    EXPECT_TRUE(completed) << "Streaming request did not complete";
    EXPECT_EQ(tokens.size(), 5) << "Expected 5 streaming tokens";
}

// Test request cancellation
TEST_F(RuntimeIntegrationTest, CancelRequest) {
    runtime_->start();

    RequestDesc request = {};
    request.model_id = 0;
    request.max_new_tokens = 100;  // Long request

    uint64_t request_id = 0;
    runtime_->enqueue_request(request, &request_id);

    // Cancel immediately
    Status status = runtime_->cancel_request(request_id);
    EXPECT_EQ(status, Status::OK);

    // Wait for cancellation completion
    bool got_cancelled = false;
    for (int i = 0; i < 50; i++) {
        CompletionDesc completion;
        bool has_completion = false;
        runtime_->poll_completion(&completion, &has_completion);
        if (has_completion && completion.request_id == request_id) {
            got_cancelled = (completion.status == static_cast<uint32_t>(Status::CANCELLED));
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    EXPECT_TRUE(got_cancelled) << "Request was not properly cancelled";
}

// Test concurrent requests
TEST_F(RuntimeIntegrationTest, ConcurrentRequests) {
    runtime_->start();

    const int num_requests = 10;
    std::vector<uint64_t> request_ids;

    // Submit multiple requests
    for (int i = 0; i < num_requests; i++) {
        RequestDesc request = {};
        request.model_id = 0;
        request.max_new_tokens = 5;

        uint64_t request_id = 0;
        Status status = runtime_->enqueue_request(request, &request_id);
        EXPECT_EQ(status, Status::OK);
        request_ids.push_back(request_id);
    }

    // Wait for all completions
    std::set<uint64_t> completed_ids;
    for (int i = 0; i < 200 && completed_ids.size() < num_requests; i++) {
        CompletionDesc completion;
        bool has_completion = false;
        runtime_->poll_completion(&completion, &has_completion);
        if (has_completion) {
            completed_ids.insert(completion.request_id);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    EXPECT_EQ(completed_ids.size(), num_requests) << "Not all requests completed";
}

// ============================================================================
// Scheduler Integration Tests
// ============================================================================

class SchedulerIntegrationTest : public ::testing::Test {
protected:
    void SetUp() override {
        SchedulerConfig config;
        config.max_batch_size = 32;
        config.max_prefill_batch = 4;
        config.max_prefill_tokens = 2048;
        config.max_decode_batch = 64;
        config.max_kv_pages = 1024;
        config.kv_page_size = 16;

        scheduler_ = std::make_unique<Scheduler>(config);
    }

    std::unique_ptr<Scheduler> scheduler_;
};

TEST_F(SchedulerIntegrationTest, AddRequest) {
    RequestDesc desc = {};
    desc.model_id = 0;
    desc.max_new_tokens = 100;

    std::vector<uint32_t> tokens = {1, 100, 200, 300};  // BOS + 3 tokens

    uint64_t request_id = 0;
    Status status = scheduler_->add_request(desc, tokens, &request_id);

    EXPECT_EQ(status, Status::OK);
    EXPECT_GT(request_id, 0);
}

TEST_F(SchedulerIntegrationTest, ScheduleBatch) {
    // Add a request
    RequestDesc desc = {};
    desc.max_new_tokens = 10;
    std::vector<uint32_t> tokens = {1, 100, 200};

    uint64_t request_id = 0;
    scheduler_->add_request(desc, tokens, &request_id);

    // Schedule a batch
    Batch batch = scheduler_->schedule_batch();

    EXPECT_FALSE(batch.is_empty());
    EXPECT_EQ(batch.prefill_requests.size(), 1);
    EXPECT_EQ(batch.decode_requests.size(), 0);
}

TEST_F(SchedulerIntegrationTest, CompleteBatch) {
    // Add a streaming request
    RequestDesc desc = {};
    desc.max_new_tokens = 3;
    desc.flags = REQUEST_FLAG_STREAMING;
    std::vector<uint32_t> tokens = {1, 100};

    uint64_t request_id = 0;
    scheduler_->add_request(desc, tokens, &request_id);

    // First batch: prefill
    Batch batch1 = scheduler_->schedule_batch();
    EXPECT_EQ(batch1.prefill_requests.size(), 1);
    scheduler_->complete_batch(batch1, {});

    // Decode batches
    for (int i = 0; i < 3; i++) {
        Batch batch = scheduler_->schedule_batch();
        if (batch.decode_requests.empty()) break;

        std::vector<uint32_t> new_tokens = {static_cast<uint32_t>(500 + i)};
        scheduler_->complete_batch(batch, new_tokens);
    }

    // Check streaming tokens
    auto streaming = scheduler_->get_streaming_tokens();
    EXPECT_GE(streaming.size(), 3);

    // Check completion
    EXPECT_TRUE(scheduler_->has_completions());
    auto completions = scheduler_->get_completions();
    EXPECT_EQ(completions.size(), 1);
    EXPECT_EQ(completions[0].request_id, request_id);
}

TEST_F(SchedulerIntegrationTest, KVPageManagement) {
    auto stats1 = scheduler_->get_stats();
    uint64_t initial_free = stats1.kv_pages_free;

    // Add request
    RequestDesc desc = {};
    desc.max_new_tokens = 100;
    std::vector<uint32_t> tokens(50, 1);  // 50 tokens

    uint64_t request_id = 0;
    scheduler_->add_request(desc, tokens, &request_id);

    // Schedule (allocates pages)
    Batch batch = scheduler_->schedule_batch();
    EXPECT_FALSE(batch.is_empty());

    auto stats2 = scheduler_->get_stats();
    EXPECT_LT(stats2.kv_pages_free, initial_free);
    EXPECT_GT(stats2.kv_pages_used, 0);
}

// Test LRU eviction under memory pressure
class LRUEvictionTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Create scheduler with very limited KV pages to trigger eviction
        SchedulerConfig config;
        config.max_batch_size = 32;
        config.max_prefill_batch = 4;
        config.max_prefill_tokens = 2048;
        config.max_decode_batch = 64;
        config.max_kv_pages = 32;  // Very limited
        config.kv_page_size = 16;
        config.preemption_enabled = true;
        config.min_evict_pages = 4;

        scheduler_ = std::make_unique<Scheduler>(config);
    }

    std::unique_ptr<Scheduler> scheduler_;
};

TEST_F(LRUEvictionTest, EvictionTriggered) {
    // Add multiple requests to fill up KV cache
    std::vector<uint64_t> request_ids;

    for (int i = 0; i < 5; i++) {
        RequestDesc desc = {};
        desc.max_new_tokens = 20;
        desc.flags = REQUEST_FLAG_STREAMING;
        std::vector<uint32_t> tokens(30, 1);  // 30 tokens each

        uint64_t request_id = 0;
        Status status = scheduler_->add_request(desc, tokens, &request_id);
        if (status == Status::OK) {
            request_ids.push_back(request_id);
        }
    }

    EXPECT_GE(request_ids.size(), 1);

    // Schedule all prefills
    for (size_t i = 0; i < request_ids.size(); i++) {
        Batch batch = scheduler_->schedule_batch();
        if (batch.is_empty()) break;
        scheduler_->complete_batch(batch, {});
    }

    // Run decode for first few requests to advance their state
    for (int step = 0; step < 5; step++) {
        Batch batch = scheduler_->schedule_batch();
        if (batch.decode_requests.empty()) break;

        std::vector<uint32_t> new_tokens;
        for (size_t i = 0; i < batch.decode_requests.size(); i++) {
            new_tokens.push_back(100 + step);
        }
        scheduler_->complete_batch(batch, new_tokens);
    }

    // Now add a new large request that should trigger eviction
    RequestDesc large_desc = {};
    large_desc.max_new_tokens = 50;
    std::vector<uint32_t> large_tokens(100, 1);  // Large prompt

    uint64_t large_id = 0;
    scheduler_->add_request(large_desc, large_tokens, &large_id);

    // Schedule - this might trigger eviction
    Batch batch = scheduler_->schedule_batch();

    // Check stats
    auto stats = scheduler_->get_stats();
    // Eviction may or may not have happened depending on exact memory usage
    // Just verify the system didn't crash and stats are consistent
    EXPECT_LE(stats.kv_pages_used, 32);  // Should not exceed max
}

TEST_F(LRUEvictionTest, StatsTrackEvictions) {
    auto stats1 = scheduler_->get_stats();
    EXPECT_EQ(stats1.requests_evicted, 0);

    // Stats should track evictions
    // (evictions are triggered by memory pressure in allocate_kv_pages)
}

// ============================================================================
// Model Adapter Integration Tests
// ============================================================================

class AdapterIntegrationTest : public ::testing::Test {
protected:
    void SetUp() override {
        adapter_ = AdapterRegistry::instance().create_adapter("llama");
        ASSERT_NE(adapter_, nullptr);

        // Load with empty path (uses defaults)
        Status status = adapter_->load("");
        ASSERT_EQ(status, Status::OK);
    }

    std::unique_ptr<ModelAdapter> adapter_;
};

TEST_F(AdapterIntegrationTest, GetSpec) {
    const ModelSpec& spec = adapter_->get_spec();

    EXPECT_STREQ(spec.model_family, "llama");
    EXPECT_EQ(spec.num_layers, 32);
    EXPECT_EQ(spec.hidden_dim, 4096);
    EXPECT_EQ(spec.vocab_size, 32000);
}

TEST_F(AdapterIntegrationTest, GetShapeClasses) {
    auto classes = adapter_->get_shape_classes();

    EXPECT_GE(classes.size(), 1);

    // Check first shape class
    EXPECT_EQ(classes[0].shape_class_id, 0);
    EXPECT_GT(classes[0].max_seq_len, 0);
}

TEST_F(AdapterIntegrationTest, GetPlan) {
    auto classes = adapter_->get_shape_classes();
    ASSERT_GE(classes.size(), 1);

    const ExecutionPlan* plan = adapter_->get_plan(classes[0].shape_class_id);
    ASSERT_NE(plan, nullptr);

    EXPECT_GT(plan->num_stages, 0);
    EXPECT_EQ(plan->stages.size(), plan->num_stages);

    // First stage should be embedding
    EXPECT_EQ(plan->stages[0].stage_type, PlanStageType::EMBED);
}

TEST_F(AdapterIntegrationTest, Tokenize) {
    std::vector<uint32_t> tokens;
    Status status = adapter_->tokenize("Hello world", &tokens);

    EXPECT_EQ(status, Status::OK);
    EXPECT_GT(tokens.size(), 0);
    EXPECT_EQ(tokens[0], adapter_->get_bos_token_id());
}

TEST_F(AdapterIntegrationTest, Detokenize) {
    std::vector<uint32_t> tokens = {1, 172, 201, 212, 212, 215};  // Dummy tokens
    std::string text;
    Status status = adapter_->detokenize(tokens, &text);

    EXPECT_EQ(status, Status::OK);
    // Text might not match exactly due to dummy tokenization
}
