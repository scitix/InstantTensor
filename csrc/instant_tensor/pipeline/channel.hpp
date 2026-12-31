#pragma once

#include <instant_tensor/constants.hpp>
#include <atomic>
#include <cstddef>
#include <utility>

namespace instanttensor {

// Unbounded SPSC mailbox for tensor/control descriptors (never payload).
// Publish one value at a time and reclaim a whole block after its last pop.
// Destroy only after both owners stop.
template<class T, std::size_t BlockSize = CHANNEL_BLOCK_SIZE> class Channel {
    static_assert(BlockSize > 0);
    struct Block {
        std::atomic<std::size_t> published{0};
        T values[BlockSize];
        Block *next = nullptr;
    };
    alignas(CACHE_LINE_SIZE) Block *head = new Block;
    std::size_t read_index = 0;
    alignas(CACHE_LINE_SIZE) Block *tail = this->head;
    std::size_t write_index = 0;
public:
    Channel() = default;
    Channel(const Channel&) = delete;
    ~Channel() {
        while (this->head) {
            Block *block = this->head;
            this->head = block->next;
            delete block;
        }
    }
    void push(T value) {
        Block *block = this->tail;
        const auto index = this->write_index;
        block->values[index] = std::move(value);
        if (index + 1 == BlockSize) {
            // Link the successor before publishing the last value. The consumer
            // may delete this block immediately after the release store.
            block->next = new Block;
            this->tail = block->next;
            this->write_index = 0;
        } else ++this->write_index;
        block->published.store(index + 1, std::memory_order_release);
    }
    bool pop(T &value) {
        Block *block = this->head;
        if (this->read_index == block->published.load(std::memory_order_acquire)) return false;
        value = std::move(block->values[this->read_index]);
        if (++this->read_index == BlockSize) {
            this->head = block->next;
            this->read_index = 0;
            delete block;
        }
        return true;
    }
};
} // namespace instanttensor
