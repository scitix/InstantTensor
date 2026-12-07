#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iterator>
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
    struct Range {
        size_t length;
        bool allocated;
    };
    using OffsetMap = std::map<size_t, Range>;

public:
    BufferAllocator(size_t capacity, size_t alignment) : alignment(alignment) {
        if (!this->alignment || (this->alignment & (this->alignment - 1)))
            throw std::invalid_argument("buffer alignment must be a nonzero power of two");
        if (!capacity || capacity % this->alignment)
            throw std::invalid_argument("buffer capacity must be positive and aligned");
        auto range = this->ranges_by_offset.emplace(0, Range{capacity, false}).first;
        this->free_ranges_by_size.emplace(std::make_pair(capacity, 0), range);
    }

    std::optional<size_t> allocate(size_t size) {
        size = std::max<size_t>(size, 1);
        size += -size & (this->alignment - 1);
        auto best_fit = this->free_ranges_by_size.lower_bound({size, 0});
        if (best_fit == this->free_ranges_by_size.end()) return std::nullopt;
        auto range = best_fit->second;
        size_t offset = range->first, length = range->second.length;
        if (size < length) {
            auto remainder = this->ranges_by_offset.emplace(
                offset + size, Range{length - size, false}).first;
            this->free_ranges_by_size.emplace(
                std::make_pair(length - size, offset + size), remainder);
        }
        this->free_ranges_by_size.erase(best_fit);
        range->second = {size, true};
        return offset;
    }

    void release(size_t offset) {
        auto range = this->ranges_by_offset.find(offset);
        if (range == this->ranges_by_offset.end() || !range->second.allocated)
            throw std::logic_error("invalid buffer release");
        range->second.allocated = false;
        if (range != this->ranges_by_offset.begin()) {
            auto previous = std::prev(range);
            if (!previous->second.allocated) {
                this->free_ranges_by_size.erase({previous->second.length, previous->first});
                previous->second.length += range->second.length;
                this->ranges_by_offset.erase(range);
                range = previous;
            }
        }
        auto next = std::next(range);
        if (next != this->ranges_by_offset.end() && !next->second.allocated) {
            this->free_ranges_by_size.erase({next->second.length, next->first});
            range->second.length += next->second.length;
            this->ranges_by_offset.erase(next);
        }
        this->free_ranges_by_size.emplace(
            std::make_pair(range->second.length, range->first), range);
    }

    bool empty() const {
        return this->ranges_by_offset.size() == 1 && !this->ranges_by_offset.begin()->second.allocated;
    }

private:
    const size_t alignment;
    OffsetMap ranges_by_offset;
    std::map<std::pair<size_t, size_t>, OffsetMap::iterator> free_ranges_by_size;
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
