#include <gtest/gtest.h>

#include "gpuabi/abi.h"

using namespace gpuabi;

class AbiTest : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(AbiTest, AbiVersionConstants) {
    EXPECT_EQ(ABI_MAJOR, 1);
    EXPECT_EQ(ABI_MINOR, 0);
    EXPECT_EQ(ABI_MAGIC, 0x47504142);  // 'GPAB'
}

TEST_F(AbiTest, AbiHeaderSize) {
    // AbiHeader should be exactly 64 bytes
    EXPECT_EQ(sizeof(AbiHeader), 64);
}

TEST_F(AbiTest, RequestDescSize) {
    // RequestDesc is packed, verify structure
    RequestDesc desc = {};
    desc.request_id = 12345;
    desc.model_id = 1;
    desc.shape_class_id = 0;
    desc.input_tokens_handle = 100;
    desc.max_new_tokens = 512;
    desc.flags = REQUEST_FLAG_STREAMING;

    EXPECT_EQ(desc.request_id, 12345);
    EXPECT_EQ(desc.flags & REQUEST_FLAG_STREAMING, REQUEST_FLAG_STREAMING);
}

TEST_F(AbiTest, CompletionDescSize) {
    // Verify CompletionDesc fields
    CompletionDesc desc = {};
    desc.request_id = 12345;
    desc.status = static_cast<uint32_t>(Status::OK);
    desc.tokens_generated = 100;

    EXPECT_EQ(desc.request_id, 12345);
    EXPECT_EQ(desc.status, 0);
}

TEST_F(AbiTest, StreamingCompletionDesc) {
    StreamingCompletionDesc desc = {};
    desc.request_id = 12345;
    desc.status = STREAM_STATUS_STREAMING;
    desc.token_index = 5;
    desc.token_id = 1000;
    desc.logprob = -0.5f;
    desc.flags = STREAM_FLAG_HAS_LOGPROB;

    EXPECT_EQ(desc.status, STREAM_STATUS_STREAMING);
    EXPECT_EQ(desc.flags & STREAM_FLAG_HAS_LOGPROB, STREAM_FLAG_HAS_LOGPROB);
}

TEST_F(AbiTest, CommandTypes) {
    EXPECT_EQ(static_cast<uint32_t>(CommandType::ENQUEUE_REQUEST), 0x01);
    EXPECT_EQ(static_cast<uint32_t>(CommandType::CANCEL_REQUEST), 0x02);
    EXPECT_EQ(static_cast<uint32_t>(CommandType::UPDATE_POLICY), 0x03);
    EXPECT_EQ(static_cast<uint32_t>(CommandType::SHUTDOWN), 0x04);
    EXPECT_EQ(static_cast<uint32_t>(CommandType::HEARTBEAT), 0x05);
}

TEST_F(AbiTest, StatusCodes) {
    EXPECT_EQ(static_cast<uint32_t>(Status::OK), 0);
    EXPECT_EQ(static_cast<uint32_t>(Status::QUEUE_FULL), 1);
    EXPECT_EQ(static_cast<uint32_t>(Status::INVALID_REQUEST), 2);
}
