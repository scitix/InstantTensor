#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <vector>

namespace instanttensor {

constexpr size_t TENSOR_ALIGNMENT = 16;

template<size_t N> class QueueStatistics {
    using Clock = std::chrono::steady_clock;
    std::array<size_t, N> counts{};
    std::array<double, N> integrals{};
    Clock::time_point start{}, end{};
    bool started = false;
public:
    void observe(std::array<size_t, N> current) {
        if (current == this->counts) return;
        auto now = Clock::now();
        if (!this->started) {
            this->start = now;
            this->started = true;
        } else {
            double elapsed = std::chrono::duration<double>(now - this->end).count();
            for (size_t i = 0; i < N; ++i) this->integrals[i] += elapsed * this->counts[i];
        }
        this->end = now;
        this->counts = current;
    }
    std::array<double, N> averages() const {
        auto result = this->integrals;
        double seconds = std::chrono::duration<double>(this->end - this->start).count();
        for (auto &value : result) value = seconds > 0 ? value / seconds : 0;
        return result;
    }
};

// Owned by one pipeline thread. Adjacent returned ranges coalesce so a large
// tensor can use the pool again after smaller tensors have left it.
class BufferAllocator {
public:
    explicit BufferAllocator(size_t capacity) : capacity(capacity) {
        if (capacity) this->free_ranges.emplace(0, capacity);
    }

    std::optional<size_t> allocate(size_t size, size_t alignment) {
        if (!alignment) throw std::invalid_argument("zero buffer alignment");
        // An empty tensor still occupies a byte until its buffer is released.
        size = std::max<size_t>(size, 1);
        for (auto it = this->free_ranges.begin(); it != this->free_ranges.end(); ++it) {
            size_t padding = (alignment - it->first % alignment) % alignment;
            if (padding > it->second || size > it->second - padding) continue;
            size_t start = it->first, length = it->second, aligned_offset = start + padding;
            this->free_ranges.erase(it);
            if (padding) this->free_ranges.emplace(start, padding);
            if (length > padding + size) this->free_ranges.emplace(aligned_offset + size, length - padding - size);
            this->allocated.emplace(aligned_offset, size);
            return aligned_offset;
        }
        return std::nullopt;
    }

    void release(size_t offset, size_t size) {
        size = std::max<size_t>(size, 1);
        auto allocation = this->allocated.find(offset);
        if (allocation == this->allocated.end() || allocation->second != size)
            throw std::logic_error("invalid buffer release");
        this->allocated.erase(allocation);
        auto next = this->free_ranges.lower_bound(offset);
        if (next != this->free_ranges.begin()) {
            auto previous = std::prev(next);
            if (previous->first + previous->second == offset) {
                offset = previous->first;
                size += previous->second;
                this->free_ranges.erase(previous);
            }
        }
        if (next != this->free_ranges.end() && offset + size == next->first) {
            size += next->second;
            this->free_ranges.erase(next);
        }
        this->free_ranges.emplace(offset, size);
    }

    bool empty() const { return this->allocated.empty(); }

private:
    size_t capacity;
    std::map<size_t, size_t> free_ranges, allocated;
};

struct TensorInfo {
    size_t file_index, file_offset, size;
    std::vector<int> target_ranks;
};

class TensorTaskPool {
public:
    TensorTaskPool(const std::vector<TensorInfo>& tensors, size_t world_size)
        : claimed(tensors.size(), false), ordered(world_size), positions(world_size, 0) {
        for (size_t id = 0; id < tensors.size(); ++id)
            for (int rank : tensors[id].target_ranks) this->ordered.at(rank).push_back(id);
        for (auto& tasks : this->ordered) {
            std::stable_sort(tasks.begin(), tasks.end(), [&](size_t a, size_t b) {
                // Exact rational comparison; avoid precision loss for huge files.
                return static_cast<unsigned __int128>(tensors[a].size) * tensors[b].target_ranks.size() >
                       static_cast<unsigned __int128>(tensors[b].size) * tensors[a].target_ranks.size();
            });
        }
    }

    int64_t claim(int rank) {
        auto& tasks = this->ordered.at(rank);
        auto& position = this->positions.at(rank);
        while (position < tasks.size()) {
            size_t id = tasks[position++];
            if (!this->claimed[id]) {
                this->claimed[id] = true;
                return static_cast<int64_t>(id);
            }
        }
        return -1;
    }

private:
    std::vector<bool> claimed;
    std::vector<std::vector<size_t>> ordered;
    std::vector<size_t> positions;
};

struct MessageSequence {
    int64_t global, source, destination;
};

class MessageSequencer {
public:
    explicit MessageSequencer(size_t world_size) : next(world_size, 0) {}
    MessageSequence allocate(int source, int destination) {
        if (source == destination) throw std::invalid_argument("self transfer");
        // A single owner assigns all three counters. Each endpoint's order is
        // a projection of the global order, so a wait cycle cannot form.
        MessageSequence result{this->global++, this->next.at(source)++, this->next.at(destination)++};
        return result;
    }
private:
    int64_t global = 0;
    std::vector<int64_t> next;
};

} // namespace instanttensor
