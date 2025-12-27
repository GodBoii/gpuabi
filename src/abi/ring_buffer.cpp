#include "gpuabi/abi.h"
#include <atomic>
#include <cstring>
#include <algorithm>

namespace gpuabi {

// Lock-free ring buffer implementation
// This is the host-side implementation; device-side is in runtime_*.cu/cpp

class RingBuffer {
public:
    RingBuffer(size_t entry_size, size_t capacity, void* shared_memory)
        : entry_size_(entry_size)
        , capacity_(capacity)
        , memory_(static_cast<uint8_t*>(shared_memory))
    {
        // Layout: head (4) | tail (4) | doorbell (4) | padding (52) | entries
        head_ = reinterpret_cast<std::atomic<uint32_t>*>(memory_);
        tail_ = reinterpret_cast<std::atomic<uint32_t>*>(memory_ + 4);
        doorbell_ = reinterpret_cast<std::atomic<uint32_t>*>(memory_ + 8);
        entries_ = memory_ + 64;  // 64-byte aligned

        // Initialize if needed
        head_->store(0, std::memory_order_relaxed);
        tail_->store(0, std::memory_order_relaxed);
        doorbell_->store(0, std::memory_order_relaxed);
    }

    // Producer side (for H2D: host is producer)
    bool try_push(const void* data, size_t size) {
        if (size > entry_size_) return false;

        uint32_t head = head_->load(std::memory_order_acquire);
        uint32_t tail = tail_->load(std::memory_order_acquire);
        uint32_t next_head = (head + 1) % capacity_;

        if (next_head == tail) {
            return false;  // Queue full
        }

        // Copy data to entry
        void* entry = entries_ + (head * entry_size_);
        std::memcpy(entry, data, size);

        // Update head
        head_->store(next_head, std::memory_order_release);

        // Ring doorbell
        doorbell_->fetch_add(1, std::memory_order_release);

        return true;
    }

    // Consumer side (for H2D: device is consumer, but host can check)
    bool try_pop(void* data, size_t max_size, size_t* actual_size) {
        uint32_t head = head_->load(std::memory_order_acquire);
        uint32_t tail = tail_->load(std::memory_order_acquire);

        if (head == tail) {
            return false;  // Queue empty
        }

        // Copy data from entry
        void* entry = entries_ + (tail * entry_size_);
        size_t copy_size = std::min(max_size, entry_size_);
        std::memcpy(data, entry, copy_size);
        if (actual_size) *actual_size = copy_size;

        // Update tail
        uint32_t next_tail = (tail + 1) % capacity_;
        tail_->store(next_tail, std::memory_order_release);

        return true;
    }

    bool is_empty() const {
        return head_->load(std::memory_order_acquire) ==
               tail_->load(std::memory_order_acquire);
    }

    bool is_full() const {
        uint32_t head = head_->load(std::memory_order_acquire);
        uint32_t tail = tail_->load(std::memory_order_acquire);
        return ((head + 1) % capacity_) == tail;
    }

    size_t size() const {
        uint32_t head = head_->load(std::memory_order_acquire);
        uint32_t tail = tail_->load(std::memory_order_acquire);
        if (head >= tail) return head - tail;
        return capacity_ - tail + head;
    }

    size_t capacity() const { return capacity_; }
    size_t entry_size() const { return entry_size_; }

    // Memory size needed for a ring buffer
    static size_t memory_size(size_t entry_size, size_t capacity) {
        return 64 + (entry_size * capacity);  // header + entries
    }

private:
    size_t entry_size_;
    size_t capacity_;
    uint8_t* memory_;
    std::atomic<uint32_t>* head_;
    std::atomic<uint32_t>* tail_;
    std::atomic<uint32_t>* doorbell_;
    uint8_t* entries_;
};

} // namespace gpuabi
