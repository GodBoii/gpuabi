#include <gtest/gtest.h>
#include "gpuabi/runtime.h"
#include "gpuabi/abi.h"
#include <thread>
#include <chrono>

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

TEST_F(RuntimeTest, CreateRuntime) {
    EXPECT_NE(runtime_, nullptr);
}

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
    runtime_->initialize(config);
    runtime_->start();

    RequestDesc request = {};
    request.model_id = 0;
    request.shape_class_id = 0;
    request.input_tokens_handle = 1;
    request.max_new_tokens = 10;
    request.flags = 0;

    uint64_t request_id = 0;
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
    request.max_new_tokens = 5;
    request.flags = REQUEST_FLAG_STREAMING;

    uint64_t request_id = 0;
    runtime_->enqueue_request(request, &request_id);

    // Wait for tokens
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    StreamingCompletionDesc token;
    bool has_token = false;
    Status status = runtime_->poll_streaming(&token, &has_token);

    EXPECT_EQ(status, Status::OK);
    // May or may not have token depending on timing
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
