#pragma once

#include <instant_tensor/common.hpp>
#include <instant_tensor/pipeline/control.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <map>
#include <optional>
#include <queue>
#include <span>
#include <stdexcept>
#include <vector>

namespace instanttensor {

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
    BufferAllocator(size_t capacity, size_t alignment) : alignment(alignment), free_bytes(capacity) {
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
        this->free_bytes -= size;
        return offset;
    }

    void release(size_t offset) {
        auto range = this->ranges_by_offset.find(offset);
        if (range == this->ranges_by_offset.end() || !range->second.allocated)
            throw std::logic_error("invalid buffer release");
        this->free_bytes += range->second.length;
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

    size_t available_bytes() const { return this->free_bytes; }

    bool empty() const {
        return this->ranges_by_offset.size() == 1 && !this->ranges_by_offset.begin()->second.allocated;
    }

private:
    const size_t alignment;
    size_t free_bytes;
    OffsetMap ranges_by_offset;
    std::map<std::pair<size_t, size_t>, OffsetMap::iterator> free_ranges_by_size;
};

struct FusedTensor {
    size_t file_index, file_offset, size;
    std::vector<int> target_ranks;
    // The scheduler and both transfer protocols use fused tensor IDs. Only user
    // delivery and release cross the boundary to original tensor IDs.
    std::vector<size_t> member_sizes{};
    size_t first_tensor_id = 0;
    size_t max_element_size = 1;

    bool try_fuse(const FusedTensor &next, size_t size_limit, size_t staging_limit) {
        // Element sizes are powers of two. Shifting the entire next group by
        // a multiple of its widest element preserves every member's alignment.
        if (this->file_index != next.file_index || this->file_offset + this->size != next.file_offset ||
            this->target_ranks.empty() || this->target_ranks != next.target_ranks ||
            this->size % next.max_element_size || this->size + next.size > size_limit ||
            this->file_offset % PAGE_SIZE + this->size + next.size > staging_limit)
            return false;

        if (this->member_sizes.empty()) this->member_sizes.push_back(this->size);
        if (next.member_sizes.empty()) this->member_sizes.push_back(next.size);
        else this->member_sizes.insert(this->member_sizes.end(), next.member_sizes.begin(), next.member_sizes.end());
        this->size += next.size;
        this->max_element_size = std::max(this->max_element_size, next.max_element_size);
        return true;
    }

    size_t tensor_count() const {
        return this->member_sizes.empty() ? 1 : this->member_sizes.size();
    }

    size_t padded_read_size() const {
        return this->size ? ROUND_UP(this->file_offset % PAGE_SIZE + this->size, PAGE_SIZE) : 0;
    }

    // The allocator reserves one page even for a zero-byte tensor.
    size_t staging_bytes() const { return std::max(PAGE_SIZE, this->padded_read_size()); }
};

inline size_t next_read_size(size_t remaining, size_t chunk_size) {
    if (remaining <= chunk_size) return remaining;
    // Both lengths are page aligned. Avoid a separate short tail request.
    if (remaining - chunk_size < chunk_size / 2 && remaining <= MAX_CHUNK_SIZE)
        return remaining;
    return chunk_size;
}

class TensorTaskPool {
    using UnclaimedTasks = std::map<size_t, size_t>; // Global order index -> tensor ID.

public:
    // The reverse index contains iterators into this pool's own map.
    TensorTaskPool(const TensorTaskPool&) = delete;
    TensorTaskPool(std::vector<FusedTensor>&&, size_t) = delete;

    // INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY controls task assignment:
    //   Empty/unset: choose the better preassignment plan, then allow stealing.
    //   SIZE: no preassignment; claim tensors by descending size bucket.
    //   TARGET_COUNT: no preassignment; claim by ascending target-rank count,
    //                 then descending size bucket within each count.
    // Both experimental modes only issue unclaimed tensors whose target_ranks
    // include the requesting rank. Each file's share of a size bucket sets
    // its frequency, preserving descending size and tensor-ID order for ties.
    // The coordinator borrows Loader's immutable metadata for eligibility checks.
    TensorTaskPool(const std::vector<FusedTensor>& tensors, size_t world_size)
        : tensor_metadata(tensors), task_by_tensor_id(tensors.size(), this->unclaimed_by_order.end()),
          rank_tasks(world_size) {
        const auto assignment_policy = _env_exp_tensor_assign_policy();
        const bool interleave_enabled = !_env_exp_disable_file_interleave();
        if (!assignment_policy.empty() && assignment_policy != "SIZE" && assignment_policy != "TARGET_COUNT")
            throw std::invalid_argument("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY must be empty, SIZE or TARGET_COUNT");

        auto tensor_order = selected_by_size(tensors);
        if (assignment_policy.empty()) {
            auto assignment = preassign(tensors, tensor_order, world_size, _env_debug());
            this->preassigned_owners = std::move(assignment.tensor_owners);
            for (size_t rank = 0; rank < world_size; ++rank)
                this->rank_tasks[rank].remaining_preassigned_bytes = assignment.bytes_by_rank[rank];
            if (interleave_enabled) this->redistribute_by_file(tensors, this->preassigned_owners);
            for (size_t tensor_id : tensor_order) {
                auto &owner = this->rank_tasks.at(this->preassigned_owners[tensor_id]);
                owner.preassigned_tensor_ids.push_back(tensor_id);
            }
        } else {
            if (assignment_policy == "TARGET_COUNT") this->sort_by_target_count(tensors, tensor_order);
            for (auto& rank_state : this->rank_tasks) rank_state.preassigned_exhaustion_reported = true;
            debug_log("Tensor scheduling: mode=%s", assignment_policy.c_str());
        }
        if (interleave_enabled) {
            for (auto& rank_state : this->rank_tasks)
                this->interleave_files(rank_state.preassigned_tensor_ids, false);
            this->interleave_files(tensor_order, assignment_policy == "TARGET_COUNT");
        }
        for (size_t order_index = 0; order_index < tensor_order.size(); ++order_index) {
            size_t tensor_id = tensor_order[order_index];
            this->task_by_tensor_id[tensor_id] = this->unclaimed_by_order.emplace_hint(
                this->unclaimed_by_order.end(), order_index, tensor_id);
        }
    }

    // Interleaving preserves byte totals. Stealing depends on runtime progress.
    static std::vector<size_t> estimate_load_bytes(const std::vector<FusedTensor>& tensors, size_t world_size) {
        return preassign(tensors, selected_by_size(tensors), world_size, false).bytes_by_rank;
    }

    std::vector<int64_t> claim_batch(int rank, size_t free_staging_bytes) {
        std::vector<int64_t> ids;
        auto &state = this->rank_tasks.at(rank);
        // Freeze the limit for this batch. Stealing and policies without
        // preassignment have zero remaining assigned bytes and use the floor.
        size_t limit = std::max(state.remaining_preassigned_bytes / CLAIM_LIMIT_DIVISOR,
                                MIN_CLAIM_LIMIT_BYTES);
        size_t budget = std::min(free_staging_bytes, limit);
        for (;;) {
            auto task = this->next_task(state, rank);
            if (task == this->unclaimed_by_order.end()) break;
            size_t id = task->second;
            size_t bytes = this->tensor_metadata[id].staging_bytes();
            // Keep the first task even when the pool is full. Leave the first
            // non-fitting successor eligible for the next claim or a steal.
            if (!ids.empty() && bytes > budget) break;
            ids.push_back(id);
            if (!this->preassigned_owners.empty()) {
                // A steal reduces the original owner's remaining work.
                auto &owner = this->rank_tasks[this->preassigned_owners[id]];
                owner.remaining_preassigned_bytes -= this->tensor_metadata[id].size;
            }
            this->task_by_tensor_id[id] = this->unclaimed_by_order.end();
            this->unclaimed_by_order.erase(task);
            if (bytes >= budget) break;
            budget -= bytes;
        }
        return ids;
    }

private:
    struct RankTasks {
        std::vector<size_t> preassigned_tensor_ids;
        size_t remaining_preassigned_bytes = 0;
        size_t preassigned_position = 0;
        size_t next_steal_index = 0;
        bool preassigned_exhaustion_reported = false;
    };

    // Advance past unavailable tasks only. The caller decides whether to
    // consume the candidate after checking its staging cost.
    UnclaimedTasks::iterator next_task(RankTasks &state, int rank) {
        while (state.preassigned_position < state.preassigned_tensor_ids.size()) {
            size_t id = state.preassigned_tensor_ids[state.preassigned_position];
            auto task = this->task_by_tensor_id[id];
            if (task != this->unclaimed_by_order.end()) return task;
            ++state.preassigned_position;
        }
        if (!state.preassigned_exhaustion_reported) {
            debug_log("Rank %d exhausted its preassigned tensors; checking for tasks to steal", rank);
            state.preassigned_exhaustion_reported = true;
        }
        // The next candidate may be taken by another rank between batches.
        auto task = this->unclaimed_by_order.lower_bound(state.next_steal_index);
        for (; task != this->unclaimed_by_order.end(); ++task) {
            state.next_steal_index = task->first;
            const auto &targets = this->tensor_metadata[task->second].target_ranks;
            if (std::binary_search(targets.begin(), targets.end(), rank)) return task;
        }
        return task;
    }

    static std::vector<size_t> selected_by_size(const std::vector<FusedTensor>& tensors) {
        std::vector<size_t> tensor_order;
        for (size_t tensor_id = 0; tensor_id < tensors.size(); ++tensor_id)
            if (!tensors[tensor_id].target_ranks.empty()) tensor_order.push_back(tensor_id);
        std::stable_sort(tensor_order.begin(), tensor_order.end(),
            [&](size_t a, size_t b) { return tensors[a].size > tensors[b].size; });

        return tensor_order;
    }

    static void sort_by_target_count(const std::vector<FusedTensor>& tensors, std::vector<size_t>& tensor_order) {
        // The input already follows descending size within each target count.
        std::stable_sort(tensor_order.begin(), tensor_order.end(), [&](size_t a, size_t b) {
            return tensors[a].target_ranks.size() < tensors[b].target_ranks.size();
        });
    }

    struct Assignment {
        std::vector<int> tensor_owners;
        std::vector<size_t> bytes_by_rank;
        size_t maximum_rank_bytes = 0;
    };

    static Assignment preassign(const std::vector<FusedTensor>& tensors, const std::vector<size_t>& size_order,
                                size_t world_size, bool log_assignment) {
        auto static_assign_tensors_to_ranks = [&](const std::vector<size_t>& tensor_order) {
            Assignment candidate{std::vector<int>(tensors.size(), -1), std::vector<size_t>(world_size)};
            auto &assigned_bytes_by_rank = candidate.bytes_by_rank;
            for (size_t tensor_id : tensor_order) {
                const auto& target_ranks = tensors[tensor_id].target_ranks;
                // target_ranks are sorted, so equal loads favor the lowest rank.
                int owner = *std::min_element(target_ranks.begin(), target_ranks.end(), [&](int a, int b) {
                    return assigned_bytes_by_rank.at(a) < assigned_bytes_by_rank.at(b);
                });
                candidate.tensor_owners[tensor_id] = owner;
                assigned_bytes_by_rank[owner] += tensors[tensor_id].size;
                candidate.maximum_rank_bytes = std::max(candidate.maximum_rank_bytes, assigned_bytes_by_rank[owner]);
            }
            return candidate;
        };
        auto size_assignment = static_assign_tensors_to_ranks(size_order);
        auto target_count_order = size_order;
        sort_by_target_count(tensors, target_count_order);
        auto target_count_assignment = static_assign_tensors_to_ranks(target_count_order);
        bool prefer_target_count = target_count_assignment.maximum_rank_bytes < size_assignment.maximum_rank_bytes;
        auto& selected_assignment = prefer_target_count ? target_count_assignment : size_assignment;
        if (log_assignment) {
            size_t assigned_bytes = 0;
            for (size_t tensor_id : size_order) assigned_bytes += tensors[tensor_id].size;
            double average_rank_bytes = static_cast<double>(assigned_bytes) / world_size;
            debug_log("Tensor preassignment: strategy=%d (%s), maximum_rank_bytes=%zu, average_rank_bytes=%.2f, max/avg=%.3f, strategy1=%zu, strategy2=%zu",
                prefer_target_count ? 2 : 1, prefer_target_count ? "target count ascending, size descending" : "size descending",
                selected_assignment.maximum_rank_bytes, average_rank_bytes, selected_assignment.maximum_rank_bytes / average_rank_bytes,
                size_assignment.maximum_rank_bytes, target_count_assignment.maximum_rank_bytes);
        }
        return std::move(selected_assignment);
    }

    static void redistribute_by_file(const std::vector<FusedTensor>& tensors, std::vector<int>& tensor_owners) {
        // Equal sizes and identical eligible ranks allow owner changes without
        // changing any rank's byte load or its quota within this group.
        using SizeAndTargetRanks = std::pair<size_t, std::vector<int>>;
        std::map<SizeAndTargetRanks, std::vector<size_t>> tensor_ids_by_size_and_targets;
        for (size_t tensor_id = 0; tensor_id < tensors.size(); ++tensor_id) {
            const auto& tensor = tensors[tensor_id];
            if (tensor.target_ranks.size() > 1)
                tensor_ids_by_size_and_targets[{tensor.size, tensor.target_ranks}].push_back(tensor_id);
        }
        for (const auto& [group_key, tensor_ids] : tensor_ids_by_size_and_targets) {
            if (tensor_ids.size() == 1) continue;
            std::map<size_t, std::vector<size_t>> tensor_ids_by_file;
            std::map<int, size_t> quota_by_rank;
            for (size_t tensor_id : tensor_ids) {
                tensor_ids_by_file[tensors[tensor_id].file_index].push_back(tensor_id);
                ++quota_by_rank[tensor_owners[tensor_id]];
            }
            std::vector<std::vector<size_t>> file_batches;
            for (auto& [file_index, file_tensor_ids] : tensor_ids_by_file)
                file_batches.push_back(std::move(file_tensor_ids));
            // Stable sorting breaks ties by file index and rank ID.
            std::stable_sort(file_batches.begin(), file_batches.end(), [](const auto& a, const auto& b) {
                return a.size() > b.size();
            });
            struct RankQuota { int rank; size_t remaining_tensors; };
            std::deque<RankQuota> rank_rotation;
            for (auto [rank, tensor_count] : quota_by_rank)
                rank_rotation.push_back({rank, tensor_count});
            std::stable_sort(rank_rotation.begin(), rank_rotation.end(), [](const auto& a, const auto& b) {
                return a.remaining_tensors > b.remaining_tensors;
            });
            // Continue the same rank rotation across files until all quotas are filled.
            for (const auto& file_tensor_ids : file_batches) {
                for (size_t tensor_id : file_tensor_ids) {
                    auto next_rank_quota = rank_rotation.front();
                    rank_rotation.pop_front();
                    tensor_owners[tensor_id] = next_rank_quota.rank;
                    if (--next_rank_quota.remaining_tensors) rank_rotation.push_back(next_rank_quota);
                }
            }
        }
    }

    void interleave_files(std::vector<size_t>& tensor_ids, bool prioritize_target_count) const {
        if (tensor_ids.size() > UINT32_MAX)
            throw std::length_error("file interleaving supports at most UINT32_MAX tensors");

        struct FileCursor {
            size_t file_index;
            std::span<const size_t> tensor_ids;
            size_t next = 0;
        };
        // Spread n tensors evenly over the bucket at positions (i + 0.5) / n.
        // For distinct files, each product is below 2*n_a*n_b <= (n_a+n_b)^2/2 < 2^63.
        auto later_position = [](const FileCursor& a, const FileCursor& b) {
            if (a.file_index == b.file_index) return a.next > b.next;
            int64_t left = (2 * static_cast<int64_t>(a.next) + 1) * std::ssize(b.tensor_ids);
            int64_t right = (2 * static_cast<int64_t>(b.next) + 1) * std::ssize(a.tensor_ids);
            return left != right ? left > right : a.file_index > b.file_index;
        };
        // Bit length groups sizes in [2^k, 2^(k+1)), with zero in its own bucket.
        auto same_bucket = [&](size_t a, size_t b) {
            const auto& left = this->tensor_metadata[a];
            const auto& right = this->tensor_metadata[b];
            return std::bit_width(left.size) == std::bit_width(right.size) &&
                   (!prioritize_target_count || left.target_ranks.size() == right.target_ranks.size());
        };
        auto first = tensor_ids.begin();
        const auto last = tensor_ids.end();
        while (first != last) {
            auto bucket_end = std::next(first);
            while (bucket_end != last && same_bucket(*first, *bucket_end))
                ++bucket_end;
            if (bucket_end == std::next(first)) {
                first = bucket_end;
                continue;
            }
            std::map<size_t, std::vector<size_t>> tensor_ids_by_file;
            for (auto task = first; task != bucket_end; ++task)
                tensor_ids_by_file[this->tensor_metadata[*task].file_index].push_back(*task);
            if (tensor_ids_by_file.size() == 1) {
                first = bucket_end;
                continue;
            }
            std::priority_queue<FileCursor, std::vector<FileCursor>, decltype(later_position)>
                files_by_position(later_position);
            for (const auto& [file_index, file_tensor_ids] : tensor_ids_by_file)
                files_by_position.push({file_index, file_tensor_ids});
            while (!files_by_position.empty()) {
                auto file = files_by_position.top();
                files_by_position.pop();
                *first++ = file.tensor_ids[file.next++];
                if (file.next < file.tensor_ids.size()) files_by_position.push(file);
            }
        }
    }

    const std::vector<FusedTensor>& tensor_metadata;
    UnclaimedTasks unclaimed_by_order;
    std::vector<UnclaimedTasks::iterator> task_by_tensor_id;
    std::vector<RankTasks> rank_tasks;
    std::vector<int> preassigned_owners;
};

class MessageSequencer {
public:
    MessageSequencer(size_t world_size, size_t comm_count) : ranks(world_size), comm_count(comm_count) {
        this->last_use.fill(-1);
    }
    MessageSequence allocate(int source, int destination) {
        if (source == destination) throw std::invalid_argument("self transfer");
        // A single owner assigns all three counters. Each endpoint's order is
        // a projection of the global order, so a wait cycle cannot form.
        auto &sender = this->ranks.at(source);
        auto &receiver = this->ranks.at(destination);
        // Prefer the oldest opposite-direction activity at either endpoint.
        // Break ties by the last use of the communicator, then by index.
        auto last_use_msn = [&](size_t comm) {
            return std::pair{std::max(sender.history[comm].last_recv, receiver.history[comm].last_send),
                             this->last_use[comm]};
        };
        int64_t selected = 0;
        for (size_t i = 1; i < this->comm_count; ++i)
            if (last_use_msn(i) < last_use_msn(selected)) selected = i;
        sender.history[selected].last_send = this->global;
        receiver.history[selected].last_recv = this->global;
        this->last_use[selected] = this->global;
        return {this->global++, sender.next_msn++, receiver.next_msn++, selected};
    }
private:
    struct RankState {
        struct History { int64_t last_send = -1, last_recv = -1; };
        std::array<History, TWO_SIDED_COMM_COUNT> history;
        int64_t next_msn = 0;
    };
    int64_t global = 0;
    std::vector<RankState> ranks;
    const size_t comm_count;
    std::array<int64_t, TWO_SIDED_COMM_COUNT> last_use;
};

} // namespace instanttensor
