#include <gtest/gtest.h>

#include <chrono>
#include <thread>

#include "gpuabi/abi.h"
#include "gpuabi/runtime.h"

using namespace gpuabi;

class RuntimeTest : public ::testing::Test {
protected:
    void SetUp() override {
        runtime_ = create_runtime();
        ASSERT_NE(runtime_, nullptr);
    }

    void TearDown() override {
        if (runtime_) {
            runtime_->stop();
        }
    }

    std::unique_ptr<Runtime> runtime_;
};

TEST_F(RuntimeTest, CreateRuntime) { EXPECT_NE(runtime_, nullptr); }

TEST_F(RuntimeTest, Initialize) {
    RuntimeConfig config = {};
    config.abi_major = ABI_MAJOR;
    config.abi_minor = ABI_MINOR;
    config.max_batch_size = 32;
    config.max_seq_len = 4096;

    Status status = runtime_->initialize(config);
    EXPECT_EQ(status, Status::OK);
}

TEST_F(RuntimeTest, StartStop) {
    RuntimeConfig config = {};
    config.abi_major = ABI_MAJOR;
    config.abi_minor = ABI_MINOR;

    runtime_->initialize(config);

    Status status = runtime_->start();
    EXPECT_EQ(status, Status::OK);

    status = runtime_->stop();
    EXPECT_EQ(status, Status::OK);
}

TEST_F(RuntimeTest, EnqueueRequest) {
    RuntimeConfig config = {};
    config.abi_major = ABI_MAJOR;
    config.max_seq_len = 10;
    runtime_->initialize(config);
    runtime_->start();

    RequestDesc request = {};
    request.model_id = 0;
    request.shape_class_id = 0;
    request.input_tokens_handle = 1;
    request.flags = 0;

    uint64_t request_id = 0;
    for (const uint32_t invalid_limit : {0u, 11u}) {
        request.max_new_tokens = invalid_limit;
        EXPECT_EQ(runtime_->enqueue_request(request, &request_id), Status::INVALID_REQUEST);
        EXPECT_EQ(request_id, 0u);
    }

    request.max_new_tokens = 10;
    Status status = runtime_->enqueue_request(request, &request_id);

    EXPECT_EQ(status, Status::OK);
    EXPECT_GT(request_id, 0);
}

TEST_F(RuntimeTest, StreamingRequest) {
    RuntimeConfig config = {};
    runtime_->initialize(config);
    runtime_->start();

    RequestDesc request = {};
    request.model_id = 0;
    request.max_new_tokens = 1;
    request.flags = REQUEST_FLAG_STREAMING;

    uint64_t request_id = 0;
    ASSERT_EQ(runtime_->enqueue_request(request, &request_id), Status::OK);
    CompletionDesc completion = {};
    bool ready = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!ready && std::chrono::steady_clock::now() < deadline) {
        ASSERT_EQ(runtime_->poll_completion(&completion, &ready), Status::OK);
        if (!ready) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    ASSERT_TRUE(ready);
    EXPECT_EQ(completion.request_id, request_id);
    EXPECT_EQ(completion.tokens_generated, 1u);
    EXPECT_EQ(completion.status, static_cast<uint32_t>(Status::OK));

    StreamingCompletionDesc token = {};
    bool has_token = false;
    ASSERT_EQ(runtime_->poll_streaming(&token, &has_token), Status::OK);
    ASSERT_TRUE(has_token);
    EXPECT_EQ(token.request_id, request_id);
    EXPECT_EQ(token.status, STREAM_STATUS_STREAMING);
    EXPECT_EQ(token.token_index, 0u);

    ASSERT_EQ(runtime_->poll_streaming(&token, &has_token), Status::OK);
    ASSERT_TRUE(has_token);
    EXPECT_EQ(token.request_id, request_id);
    EXPECT_EQ(token.status, STREAM_STATUS_COMPLETE);
    EXPECT_NE(token.flags & STREAM_FLAG_FINAL, 0u);

    ASSERT_EQ(runtime_->poll_streaming(&token, &has_token), Status::OK);
    EXPECT_FALSE(has_token);
}

TEST_F(RuntimeTest, CancelRequest) {
    RuntimeConfig config = {};
    runtime_->initialize(config);
    runtime_->start();

    RequestDesc request = {};
    request.max_new_tokens = 100;  // Long request

    uint64_t request_id = 0;
    runtime_->enqueue_request(request, &request_id);

    Status status = runtime_->cancel_request(request_id);
    EXPECT_EQ(status, Status::OK);
}

TEST_F(RuntimeTest, GetStats) {
    RuntimeConfig config = {};
    runtime_->initialize(config);
    runtime_->start();

    RuntimeStats stats = runtime_->get_stats();
    EXPECT_GE(stats.requests_processed, 0);
    EXPECT_GE(stats.tokens_generated, 0);
}
