#include <gtest/gtest.h>

#include "gpuabi/abi.h"
#include "gpuabi/memory.h"

using namespace gpuabi;

class MemoryPoolTest : public ::testing::Test {
protected:
    void SetUp() override {
        pool_ = create_memory_pool(1024 * 1024);  // 1 MB pool
        ASSERT_NE(pool_, nullptr);
    }

    std::unique_ptr<MemoryPool> pool_;
};

TEST_F(MemoryPoolTest, CreatePool) {
    EXPECT_NE(pool_, nullptr);
    EXPECT_EQ(pool_->get_total_size(), 1024 * 1024);
    EXPECT_EQ(pool_->get_free_size(), 1024 * 1024);
    EXPECT_EQ(pool_->get_allocated_size(), 0);
}

TEST_F(MemoryPoolTest, Allocate) {
    BufferHandle handle = 0;
    Status status = pool_->allocate(1024, &handle);

    EXPECT_EQ(status, Status::OK);
    EXPECT_NE(handle, 0);
    EXPECT_EQ(pool_->get_allocated_size(), 1024);
}

TEST_F(MemoryPoolTest, AllocateAndFree) {
    BufferHandle handle = 0;
    pool_->allocate(1024, &handle);

    Status status = pool_->free(handle);
    EXPECT_EQ(status, Status::OK);
    EXPECT_EQ(pool_->get_allocated_size(), 0);
}

TEST_F(MemoryPoolTest, GetPointer) {
    BufferHandle handle = 0;
    pool_->allocate(1024, &handle);

    void* ptr = pool_->get_pointer(handle);
    EXPECT_NE(ptr, nullptr);
}

TEST_F(MemoryPoolTest, GetSize) {
    BufferHandle handle = 0;
    pool_->allocate(1024, &handle);

    size_t size = pool_->get_size(handle);
    EXPECT_EQ(size, 1024);
}

TEST_F(MemoryPoolTest, OutOfMemory) {
    BufferHandle handle = 0;
    Status status = pool_->allocate(2 * 1024 * 1024, &handle);  // 2 MB > 1 MB pool

    EXPECT_EQ(status, Status::OUT_OF_MEMORY);
}

TEST_F(MemoryPoolTest, InvalidHandle) {
    Status status = pool_->free(999);  // Invalid handle
    EXPECT_EQ(status, Status::INVALID_BUFFER);
}

class KVCacheTest : public ::testing::Test {
protected:
    void SetUp() override {
        KVCacheConfig config = {};
        config.page_size = 16;
        config.max_pages = 100;
        config.num_layers = 32;
        config.num_heads = 32;
        config.head_dim = 128;

        cache_ = create_kv_cache(config);
        ASSERT_NE(cache_, nullptr);
    }

    std::unique_ptr<KVCache> cache_;
};

TEST_F(KVCacheTest, CreateCache) {
    EXPECT_NE(cache_, nullptr);
    EXPECT_EQ(cache_->get_total_pages(), 100);
    EXPECT_EQ(cache_->get_free_pages(), 100);
}

TEST_F(KVCacheTest, AllocatePage) {
    uint32_t page_id = 0;
    Status status = cache_->allocate_page(&page_id);

    EXPECT_EQ(status, Status::OK);
    EXPECT_EQ(cache_->get_free_pages(), 99);
}

TEST_F(KVCacheTest, FreePage) {
    uint32_t page_id = 0;
    cache_->allocate_page(&page_id);

    Status status = cache_->free_page(page_id);
    EXPECT_EQ(status, Status::OK);
    EXPECT_EQ(cache_->get_free_pages(), 100);
}

TEST_F(KVCacheTest, GetPagePointer) {
    uint32_t page_id = 0;
    cache_->allocate_page(&page_id);

    void* ptr = cache_->get_page_pointer(page_id);
    EXPECT_NE(ptr, nullptr);
}

TEST_F(KVCacheTest, AllocateAllPages) {
    for (int i = 0; i < 100; i++) {
        uint32_t page_id = 0;
        Status status = cache_->allocate_page(&page_id);
        EXPECT_EQ(status, Status::OK);
    }

    // Next allocation should fail
    uint32_t page_id = 0;
    Status status = cache_->allocate_page(&page_id);
    EXPECT_EQ(status, Status::OUT_OF_MEMORY);
}
