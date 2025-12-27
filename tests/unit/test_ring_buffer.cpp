#include <gtest/gtest.h>
#include <cstdint>
#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

// Include the ring buffer implementation directly for testing
// In production, this would be a proper header

namespace gpuabi {

class RingBuffer {
public:
    RingBuffer(size_t entry_size, size_t capacity, void* shared_memory)
        : entry_size_(entry_size)
        , capacity_(capacity)
        , memory_(static_cast<uint8_t*>(shared_memory))
    {
        head_ = reinterpret_cast<std::atomic<uint32_t>*>(memory_);
        tail_ = reinterpret_cast<std::atomic<uint32_t>*>(memory_ + 4);
        doorbell_ = reinterpret_cast<std::atomic<uint32_t>*>(memory_ + 8);
        entries_ = memory_ + 64;

        head_->store(0, std::memory_order_relaxed);
        tail_->store(0, std::memory_order_relaxed);
        doorbell_->store(0, std::memory_order_relaxed);
    }

    bool try_push(const void* data, size_t size) {
        if (size > entry_size_) return false;

        uint32_t head = head_->load(std::memory_order_acquire);
        uint32_t tail = tail_->load(std::memory_order_acquire);
        uint32_t next_head = (head + 1) % capacity_;

        if (next_head == tail) {
            return false;
        }

        void* entry = entries_ + (head * entry_size_);
        std::memcpy(entry, data, size);

        head_->store(next_head, std::memory_order_release);
        doorbell_->fetch_add(1, std::memory_order_release);

        return true;
    }

    bool try_pop(void* data, size_t max_size, size_t* actual_size) {
        uint32_t head = head_->load(std::memory_order_acquire);
        uint32_t tail = tail_->load(std::memory_order_acquire);

        if (head == tail) {
            return false;
        }

        void* entry = entries_ + (tail * entry_size_);
        size_t copy_size = std::min(max_size, entry_size_);
        std::memcpy(data, entry, copy_size);
        if (actual_size) *actual_size = copy_size;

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

    static size_t memory_size(size_t entry_size, size_t capacity) {
        return 64 + (entry_size * capacity);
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

using namespace gpuabi;

class RingBufferTest : public ::testing::Test {
protected:
    void SetUp() override {
        size_t mem_size = RingBuffer::memory_size(64, 16);
        memory_ = new uint8_t[mem_size];
        std::memset(memory_, 0, mem_size);
        buffer_ = std::make_unique<RingBuffer>(64, 16, memory_);
    }

    void TearDown() override {
        buffer_.reset();
        delete[] memory_;
    }

    uint8_t* memory_;
    std::unique_ptr<RingBuffer> buffer_;
};

TEST_F(RingBufferTest, InitiallyEmpty) {
    EXPECT_TRUE(buffer_->is_empty());
    EXPECT_FALSE(buffer_->is_full());
    EXPECT_EQ(buffer_->size(), 0);
}

TEST_F(RingBufferTest, PushPop) {
    uint64_t data = 0x12345678ABCDEF00;

    EXPECT_TRUE(buffer_->try_push(&data, sizeof(data)));
    EXPECT_FALSE(buffer_->is_empty());
    EXPECT_EQ(buffer_->size(), 1);

    uint64_t result = 0;
    size_t actual_size = 0;
    EXPECT_TRUE(buffer_->try_pop(&result, sizeof(result), &actual_size));

    EXPECT_EQ(result, data);
    EXPECT_TRUE(buffer_->is_empty());
}

TEST_F(RingBufferTest, PopEmpty) {
    uint64_t result = 0;
    size_t actual_size = 0;
    EXPECT_FALSE(buffer_->try_pop(&result, sizeof(result), &actual_size));
}

TEST_F(RingBufferTest, FillBuffer) {
    uint64_t data = 0;

    // Fill to capacity - 1 (one slot always empty)
    for (int i = 0; i < 15; i++) {
        data = i;
        EXPECT_TRUE(buffer_->try_push(&data, sizeof(data)));
    }

    EXPECT_TRUE(buffer_->is_full());
    EXPECT_EQ(buffer_->size(), 15);

    // Next push should fail
    data = 100;
    EXPECT_FALSE(buffer_->try_push(&data, sizeof(data)));
}

TEST_F(RingBufferTest, FIFO) {
    for (int i = 0; i < 10; i++) {
        uint64_t data = i;
        buffer_->try_push(&data, sizeof(data));
    }

    for (int i = 0; i < 10; i++) {
        uint64_t result = 0;
        size_t actual_size = 0;
        EXPECT_TRUE(buffer_->try_pop(&result, sizeof(result), &actual_size));
        EXPECT_EQ(result, static_cast<uint64_t>(i));
    }
}

TEST_F(RingBufferTest, Wraparound) {
    // Push and pop multiple times to cause wraparound
    for (int round = 0; round < 5; round++) {
        for (int i = 0; i < 10; i++) {
            uint64_t data = round * 100 + i;
            EXPECT_TRUE(buffer_->try_push(&data, sizeof(data)));
        }

        for (int i = 0; i < 10; i++) {
            uint64_t result = 0;
            size_t actual_size = 0;
            EXPECT_TRUE(buffer_->try_pop(&result, sizeof(result), &actual_size));
            EXPECT_EQ(result, static_cast<uint64_t>(round * 100 + i));
        }

        EXPECT_TRUE(buffer_->is_empty());
    }
}

TEST_F(RingBufferTest, OversizedData) {
    // Try to push data larger than entry size
    uint8_t large_data[128] = {};
    EXPECT_FALSE(buffer_->try_push(large_data, sizeof(large_data)));
}

TEST_F(RingBufferTest, MemorySize) {
    size_t size = RingBuffer::memory_size(64, 16);
    EXPECT_EQ(size, 64 + 64 * 16);  // header + entries
}

// Concurrent test
TEST_F(RingBufferTest, ConcurrentPushPop) {
    const int num_items = 1000;
    std::atomic<int> pushed{0};
    std::atomic<int> popped{0};

    std::thread producer([&]() {
        for (int i = 0; i < num_items; i++) {
            uint64_t data = i;
            while (!buffer_->try_push(&data, sizeof(data))) {
                std::this_thread::yield();
            }
            pushed++;
        }
    });

    std::thread consumer([&]() {
        std::vector<uint64_t> received;
        while (popped < num_items) {
            uint64_t result = 0;
            size_t actual_size = 0;
            if (buffer_->try_pop(&result, sizeof(result), &actual_size)) {
                received.push_back(result);
                popped++;
            } else {
                std::this_thread::yield();
            }
        }

        // Verify FIFO order
        for (int i = 0; i < num_items; i++) {
            EXPECT_EQ(received[i], static_cast<uint64_t>(i));
        }
    });

    producer.join();
    consumer.join();

    EXPECT_EQ(pushed.load(), num_items);
    EXPECT_EQ(popped.load(), num_items);
    EXPECT_TRUE(buffer_->is_empty());
}
