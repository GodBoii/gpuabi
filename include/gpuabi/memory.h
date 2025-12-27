#pragma once

#include "gpuabi/abi.h"
#include <cstdint>
#include <cstddef>
#include <memory>
#include <vector>

namespace gpuabi {

// Handle type encoding (high 4 bits)
constexpr uint64_t HANDLE_TYPE_MASK   = 0xF000000000000000ULL;
constexpr uint64_t HANDLE_TYPE_INPUT  = 0x1000000000000000ULL;
constexpr uint64_t HANDLE_TYPE_OUTPUT = 0x2000000000000000ULL;
constexpr uint64_t HANDLE_TYPE_LOGPROB = 0x3000000000000000ULL;
constexpr uint64_t HANDLE_TYPE_STAGING = 0x4000000000000000ULL;

// Buffer types for allocation
enum class BufferType : uint32_t {
    INPUT   = 1,
    OUTPUT  = 2,
    LOGPROB = 3,
    STAGING = 4,
};

// Memory pool interface
class MemoryPool {
public:
    virtual ~MemoryPool() = default;

    // Allocation
    virtual Status allocate(size_t size, BufferHandle* handle) = 0;
    virtual Status free(BufferHandle handle) = 0;

    // Access
    virtual void* get_pointer(BufferHandle handle) const = 0;
    virtual size_t get_size(BufferHandle handle) const = 0;

    // Stats
    virtual size_t get_total_size() const = 0;
    virtual size_t get_allocated_size() const = 0;
    virtual size_t get_free_size() const = 0;
};

// Factory function
std::unique_ptr<MemoryPool> create_memory_pool(size_t size);

// KV cache configuration
struct KVCacheConfig {
    uint32_t page_size = 16;      // Tokens per page
    uint32_t max_pages = 1024;    // Maximum number of pages
    uint32_t num_layers = 32;     // Number of transformer layers
    uint32_t num_heads = 32;      // Number of attention heads
    uint32_t head_dim = 128;      // Dimension per head
};

// KV cache interface
class KVCache {
public:
    virtual ~KVCache() = default;

    // Page allocation
    virtual Status allocate_page(uint32_t* page_id) = 0;
    virtual Status free_page(uint32_t page_id) = 0;

    // Access
    virtual void* get_page_pointer(uint32_t page_id) const = 0;

    // Query
    virtual const KVCacheConfig& get_config() const = 0;
    virtual size_t get_total_pages() const = 0;
    virtual size_t get_free_pages() const = 0;
};

// Factory function
std::unique_ptr<KVCache> create_kv_cache(const KVCacheConfig& config);

} // namespace gpuabi
