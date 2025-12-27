#include "gpuabi/memory.h"
#include <unordered_map>
#include <mutex>
#include <cstdlib>

namespace gpuabi {

// Mock memory pool implementation

class MockMemoryPool : public MemoryPool {
public:
    MockMemoryPool(size_t pool_size)
        : pool_size_(pool_size)
        , allocated_(0)
        , next_handle_(1)
    {}

    ~MockMemoryPool() override {
        // Free all allocations
        for (auto& [handle, ptr] : allocations_) {
            std::free(ptr);
        }
    }

    Status allocate(size_t size, BufferHandle* handle) override {
        std::lock_guard<std::mutex> lock(mutex_);

        if (allocated_ + size > pool_size_) {
            return Status::OUT_OF_MEMORY;
        }

        void* ptr = std::malloc(size);
        if (!ptr) {
            return Status::OUT_OF_MEMORY;
        }

        *handle = next_handle_++;
        allocations_[*handle] = ptr;
        sizes_[*handle] = size;
        allocated_ += size;

        return Status::OK;
    }

    Status free(BufferHandle handle) override {
        std::lock_guard<std::mutex> lock(mutex_);

        auto it = allocations_.find(handle);
        if (it == allocations_.end()) {
            return Status::INVALID_BUFFER;
        }

        std::free(it->second);
        allocated_ -= sizes_[handle];
        allocations_.erase(it);
        sizes_.erase(handle);

        return Status::OK;
    }

    void* get_pointer(BufferHandle handle) const override {
        std::lock_guard<std::mutex> lock(mutex_);

        auto it = allocations_.find(handle);
        if (it == allocations_.end()) {
            return nullptr;
        }
        return it->second;
    }

    size_t get_size(BufferHandle handle) const override {
        std::lock_guard<std::mutex> lock(mutex_);

        auto it = sizes_.find(handle);
        if (it == sizes_.end()) {
            return 0;
        }
        return it->second;
    }

    size_t get_total_size() const override {
        return pool_size_;
    }

    size_t get_allocated_size() const override {
        return allocated_;
    }

    size_t get_free_size() const override {
        return pool_size_ - allocated_;
    }

private:
    size_t pool_size_;
    size_t allocated_;
    BufferHandle next_handle_;

    mutable std::mutex mutex_;
    std::unordered_map<BufferHandle, void*> allocations_;
    std::unordered_map<BufferHandle, size_t> sizes_;
};

std::unique_ptr<MemoryPool> create_memory_pool(size_t size) {
    return std::make_unique<MockMemoryPool>(size);
}

// Mock KV cache implementation

class MockKVCache : public KVCache {
public:
    MockKVCache(const KVCacheConfig& config)
        : config_(config)
        , next_page_(0)
    {
        // Allocate all pages upfront
        size_t page_bytes = config.page_size * config.num_layers *
                           config.num_heads * config.head_dim * 2 * sizeof(float);  // K + V

        for (uint32_t i = 0; i < config.max_pages; i++) {
            void* ptr = std::malloc(page_bytes);
            if (ptr) {
                pages_.push_back(ptr);
                free_pages_.push_back(i);
            }
        }
    }

    ~MockKVCache() override {
        for (void* ptr : pages_) {
            std::free(ptr);
        }
    }

    Status allocate_page(uint32_t* page_id) override {
        std::lock_guard<std::mutex> lock(mutex_);

        if (free_pages_.empty()) {
            return Status::OUT_OF_MEMORY;
        }

        *page_id = free_pages_.back();
        free_pages_.pop_back();

        return Status::OK;
    }

    Status free_page(uint32_t page_id) override {
        std::lock_guard<std::mutex> lock(mutex_);

        if (page_id >= pages_.size()) {
            return Status::INVALID_BUFFER;
        }

        free_pages_.push_back(page_id);
        return Status::OK;
    }

    void* get_page_pointer(uint32_t page_id) const override {
        if (page_id >= pages_.size()) {
            return nullptr;
        }
        return pages_[page_id];
    }

    const KVCacheConfig& get_config() const override {
        return config_;
    }

    size_t get_total_pages() const override {
        return pages_.size();
    }

    size_t get_free_pages() const override {
        return free_pages_.size();
    }

private:
    KVCacheConfig config_;
    uint32_t next_page_;

    mutable std::mutex mutex_;
    std::vector<void*> pages_;
    std::vector<uint32_t> free_pages_;
};

std::unique_ptr<KVCache> create_kv_cache(const KVCacheConfig& config) {
    return std::make_unique<MockKVCache>(config);
}

} // namespace gpuabi
