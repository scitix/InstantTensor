#pragma once

#include <instant_tensor/common.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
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
    // INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY controls task assignment:
    //   Empty/unset: choose the better preassignment plan, then allow stealing.
    //   SIZE: no preassignment; claim tensors by descending size.
    //   TARGET_COUNT: no preassignment; claim by ascending target-rank count,
    //                 then descending size within each count.
    // Both experimental modes only issue unclaimed tensors whose target_ranks
    // include the requesting rank. Equal-priority tensors rotate across files,
    // preserving tensor-ID order within each file.
    TensorTaskPool(const std::vector<TensorInfo>& tensors, size_t world_size)
        : claimed(tensors.size(), false), rank_tasks(world_size) {
        auto mode = _env_exp_tensor_assign_policy();
        bool disable_file_interleave = _env_exp_disable_file_interleave();
        if (!mode.empty() && mode != "SIZE" && mode != "TARGET_COUNT")
            throw std::invalid_argument("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY must be empty, SIZE or TARGET_COUNT");
        std::vector<size_t> size_order;
        size_t assigned_bytes = 0;
        for (size_t id = 0; id < tensors.size(); ++id) {
            if (tensors[id].target_ranks.empty()) continue;
            size_order.push_back(id);
            assigned_bytes += tensors[id].size;
        }
        auto compare_size = [&](size_t a, size_t b) {
            return tensors[a].size > tensors[b].size;
        };
        auto compare_target_count_and_size = [&](size_t a, size_t b) {
            if (tensors[a].target_ranks.size() != tensors[b].target_ranks.size())
                return tensors[a].target_ranks.size() < tensors[b].target_ranks.size();
            return compare_size(a, b);
        };
        auto equal_priority = [](auto compare) {
            return [compare](size_t a, size_t b) {
                return !compare(a, b) && !compare(b, a);
            };
        };
        auto interleave_files = [&](std::vector<size_t>::iterator first,
                                    std::vector<size_t>::iterator last, auto same_priority) {
            if (disable_file_interleave) return;
            while (first != last) {
                auto group_end = std::next(first);
                while (group_end != last && same_priority(*first, *group_end))
                    ++group_end;
                if (group_end == std::next(first)) {
                    first = group_end;
                    continue;
                }
                std::map<size_t, std::deque<size_t>> tasks_by_file;
                for (auto task = first; task != group_end; ++task)
                    tasks_by_file[tensors[*task].file_index].push_back(*task);
                auto output = first;
                while (!tasks_by_file.empty()) {
                    for (auto file = tasks_by_file.begin(); file != tasks_by_file.end();) {
                        *output++ = file->second.front();
                        file->second.pop_front();
                        if (file->second.empty()) file = tasks_by_file.erase(file);
                        else ++file;
                    }
                }
                first = group_end;
            }
        };
        std::stable_sort(size_order.begin(), size_order.end(), compare_size);
        interleave_files(size_order.begin(), size_order.end(), equal_priority(compare_size));
        // Stable sorting preserves the existing order among equal-priority tensors.
        auto target_count_order = size_order;
        std::stable_sort(target_count_order.begin(), target_count_order.end(), compare_target_count_and_size);
        interleave_files(target_count_order.begin(), target_count_order.end(), equal_priority(compare_target_count_and_size));

        if (!mode.empty()) {
            const auto& order = mode == "SIZE" ? size_order : target_count_order;
            for (size_t id : order)
                for (int rank : tensors[id].target_ranks) this->rank_tasks.at(rank).tensor_ids.push_back(id);
            for (auto& rank_state : this->rank_tasks) {
                auto& tasks = rank_state.tensor_ids;
                interleave_files(tasks.begin(), tasks.end(), equal_priority([&](size_t a, size_t b) {
                    return mode == "SIZE" ? compare_size(a, b) : compare_target_count_and_size(a, b);
                }));
                rank_state.preassigned_exhaustion_reported = true;
            }
            debug_log("Tensor scheduling: mode=%s", mode.c_str());
            return;
        }

        struct Assignment {
            std::vector<int> owners;
            size_t maximum_load = 0;
        };
        auto static_assign_tensors_to_ranks = [&](const std::vector<size_t>& order) {
            Assignment result{std::vector<int>(tensors.size(), -1)};
            std::vector<size_t> rank_loads(world_size, 0);
            for (size_t id : order) {
                const auto& targets = tensors[id].target_ranks;
                // target_ranks are sorted, so equal loads favor the lowest rank.
                int owner = *std::min_element(targets.begin(), targets.end(), [&](int a, int b) {
                    return rank_loads.at(a) < rank_loads.at(b);
                });
                result.owners[id] = owner;
                rank_loads[owner] += tensors[id].size;
                result.maximum_load = std::max(result.maximum_load, rank_loads[owner]);
            }
            return result;
        };
        auto size_assignment = static_assign_tensors_to_ranks(size_order);
        auto target_count_assignment = static_assign_tensors_to_ranks(target_count_order);
        bool use_target_count = target_count_assignment.maximum_load < size_assignment.maximum_load;
        const auto& assignment = use_target_count ? target_count_assignment : size_assignment;
        double average_rank_bytes = static_cast<double>(assigned_bytes) / world_size;
        debug_log("Tensor preassignment: strategy=%d (%s), maximum_rank_bytes=%zu, average_rank_bytes=%.2f, max/avg=%.3f, strategy1=%zu, strategy2=%zu",
            use_target_count ? 2 : 1, use_target_count ? "target count ascending, size descending" : "size descending",
            assignment.maximum_load, average_rank_bytes, assignment.maximum_load / average_rank_bytes,
            size_assignment.maximum_load, target_count_assignment.maximum_load);

        // Each rank consumes its assigned tensors first, then eligible steals.
        // Both sections follow descending size and interleave equal-size tasks across files.
        for (size_t id : size_order) this->rank_tasks.at(assignment.owners[id]).tensor_ids.push_back(id);
        for (auto& rank_state : this->rank_tasks)
            rank_state.preassigned_count = rank_state.tensor_ids.size(); // statically assigned
        for (size_t id : size_order)
            for (int rank : tensors[id].target_ranks)
                if (rank != assignment.owners[id]) this->rank_tasks.at(rank).tensor_ids.push_back(id); // dynamically stealable
        for (auto& rank_state : this->rank_tasks) {
            auto& tasks = rank_state.tensor_ids;
            auto assigned_end = tasks.begin() + rank_state.preassigned_count;
            interleave_files(tasks.begin(), assigned_end, equal_priority(compare_size));
            interleave_files(assigned_end, tasks.end(), equal_priority(compare_size));
        }
    }

    int64_t claim(int rank) {
        auto& rank_state = this->rank_tasks.at(rank);
        for (;;) {
            if (rank_state.consume_position == rank_state.preassigned_count && !rank_state.preassigned_exhaustion_reported) {
                debug_log("Rank %d exhausted its preassigned tensors; checking for tasks to steal", rank);
                rank_state.preassigned_exhaustion_reported = true;
            }
            if (rank_state.consume_position == rank_state.tensor_ids.size()) return -1;
            size_t id = rank_state.tensor_ids[rank_state.consume_position++];
            if (!this->claimed[id]) {
                this->claimed[id] = true;
                return static_cast<int64_t>(id);
            }
        }
    }

private:
    struct RankTasks {
        std::vector<size_t> tensor_ids;
        size_t consume_position = 0;
        size_t preassigned_count = 0;
        bool preassigned_exhaustion_reported = false;
    };
    std::vector<bool> claimed;
    std::vector<RankTasks> rank_tasks;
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
