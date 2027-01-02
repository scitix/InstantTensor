#include <instant_tensor/pipeline/scheduling.hpp>
#include <instant_tensor/pipeline/channel.hpp>
#include <instant_tensor/pipeline/transfer_topology.hpp>
#include <cassert>
#include <numeric>
#include <random>
#include <thread>
using namespace instanttensor;

constexpr size_t MiB = 1ULL << 20;

// A zero-byte budget exercises the same one-at-a-time scheduling order.
static int64_t claim_one(TensorTaskPool &pool, int rank) {
    auto ids = pool.claim_batch(rank, 0);
    assert(ids.size() <= 1);
    return ids.empty() ? -1 : ids.front();
}

static void test_claim_budget() {
    const std::vector<FusedTensor> tensors{
        {0, 0, 129 * MiB, {0}}, {0, 0, 80 * MiB, {0}}, {0, 0, 64 * MiB, {0}},
        {0, 0, 16 * MiB, {0}}, {0, 1, PAGE_SIZE, {0}}, {0, 0, 0, {0}}};
    for (auto policy : {"", "SIZE", "TARGET_COUNT"}) {
        setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", policy, 1);
        TensorTaskPool pool(tensors, 1);
        assert(pool.claim_batch(0, 128 * MiB) == std::vector<int64_t>{0});
        // Do not skip 64 MiB to fit 16 MiB into the remaining 48 MiB.
        assert(pool.claim_batch(0, 128 * MiB) == std::vector<int64_t>{1});
        assert((pool.claim_batch(0, 80 * MiB) == std::vector<int64_t>{2, 3}));
        assert(pool.claim_batch(0, 2 * PAGE_SIZE) == std::vector<int64_t>{4});
        assert(pool.claim_batch(0, 0) == std::vector<int64_t>{5});
        assert(pool.claim_batch(0, 0).empty());
    }
    const std::vector<FusedTensor> empty(4, {0, 0, 0, {0}});
    TensorTaskPool pool(empty, 1);
    assert((pool.claim_batch(0, 2 * PAGE_SIZE) == std::vector<int64_t>{0, 1}));
    assert((pool.claim_batch(0, 3 * PAGE_SIZE) == std::vector<int64_t>{2, 3}));
}

static void test_adaptive_claims() {
    setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", "", 1);
    constexpr size_t size = 64 * MiB;
    constexpr size_t free_bytes = 512 * MiB;
    const std::vector<FusedTensor> tensors(64, {0, 0, size, {0, 1}});
    TensorTaskPool pool(tensors, 2);
    // The ranks start with 32 tensors each. Recompute the limit only between batches.
    assert(pool.claim_batch(0, free_bytes).size() == 4);
    assert(pool.claim_batch(0, free_bytes).size() == 3);
    assert(pool.claim_batch(0, size).size() == 1);
    for (int i = 0; i < 24; ++i) assert(pool.claim_batch(0, size).size() == 1);

    // Stealing two tensors leaves rank 1 with 30, reducing its first batch to three.
    assert(pool.claim_batch(0, free_bytes).size() == 2);
    assert(pool.claim_batch(1, free_bytes).size() == 3);

    for (auto policy : {"SIZE", "TARGET_COUNT"}) {
        setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", policy, 1);
        TensorTaskPool shared(tensors, 2);
        assert(shared.claim_batch(0, free_bytes).size() == 2);
    }
}

static void test_transfer_topology(const std::vector<int> &nodes) {
    // Exhaust every nonempty target mask and every eligible storage reader.
    for (auto policy : {TransferPolicy::MEMORY_FIRST, TransferPolicy::NETWORK_FIRST}) {
        TransferTopology topology(nodes, policy);
        for (unsigned mask = 1; mask < (1u << nodes.size()); ++mask) {
            std::vector<int> targets;
            unsigned target_nodes = 0;
            for (int rank = 0; rank < int(nodes.size()); ++rank) {
                if (mask & (1u << rank)) {
                    targets.push_back(rank);
                    target_nodes |= 1u << nodes[rank];
                }
            }
            for (int origin : targets) {
                unsigned visited = 0;
                int remote_hops = 0;
                auto visit = [&](auto &self, int rank, int phase) -> void {
                    assert((mask & (1u << rank)) && !(visited & (1u << rank)));
                    visited |= 1u << rank;
                    assert(phase < reserved_buffer_count(policy));
                    auto next = topology.destinations(targets, origin, rank);
                    for (int child : {next.remote, next.local}) {
                        if (child < 0) continue;
                        assert((child == next.remote) == (nodes[rank] != nodes[child]));
                        if (child == next.remote) ++remote_hops;
                        self(self, child, phase + (topology.logical_rank(child) < topology.logical_rank(rank)));
                    }
                };
                visit(visit, origin, 0);
                assert(visited == mask && remote_hops == std::popcount(target_nodes) - 1);
            }
        }
    }
}

static void test_transfer_paths() {
    std::vector<int> nodes(32), targets(32);
    std::iota(targets.begin(), targets.end(), 0);
    for (int rank : targets) nodes[rank] = rank / 8;
    TransferTopology memory(nodes, TransferPolicy::MEMORY_FIRST);
    TransferTopology network(nodes, TransferPolicy::NETWORK_FIRST);
    assert(memory.destinations(targets, 24, 24).remote == 1);
    assert(network.destinations(targets, 24, 24).remote == 0);
    assert(network.destinations(targets, 24, 0).local == 1);
    // The original sender to node 1 is unchanged after switching node 0's receiver.
    auto branch = network.destinations(targets, 24, 1);
    assert(branch.remote == 9 && branch.local == 2);
    std::vector<int> sends(32), receives(32);
    for (int origin : targets) for (int rank : targets) {
        int peer = network.destinations(targets, origin, rank).remote;
        if (peer >= 0) {
            assert(rank % 8 == peer % 8);
            ++sends[rank];
            ++receives[peer];
        }
    }
    for (int rank : targets) assert(sends[rank] == 3 && receives[rank] == 3);

    // With node 1 first reached at local rank 2, node 0 sends from its
    // latest eligible predecessor, rank 1. Node 3 does not participate.
    targets = {0, 1, 10, 18};
    assert(memory.destinations(targets, 0, 0).remote == -1);
    assert(memory.destinations(targets, 0, 1).remote == 10);
    assert(memory.destinations(targets, 0, 10).remote == 18);
    targets = {0, 1, 9, 10, 16, 17};
    assert(network.destinations(targets, 0, 16).remote == 9);
    // 3 -> 1 -> 0 decreases logical rank twice and requires the third phase.
    const std::vector<int> pair_of_nodes{0, 0, 1, 1};
    TransferTopology two_wraps(pair_of_nodes, TransferPolicy::NETWORK_FIRST);
    targets = {0, 1, 2, 3};
    assert(two_wraps.destinations(targets, 3, 3).remote == 1);
    assert(two_wraps.destinations(targets, 3, 1).local == 0);
}

int main() {
    constexpr size_t chunk = 8 * MiB;
    assert(next_read_size(PAGE_SIZE, chunk) == PAGE_SIZE);
    assert(next_read_size(chunk + PAGE_SIZE, chunk) == chunk + PAGE_SIZE);
    assert(next_read_size(chunk + chunk / 2 - PAGE_SIZE, chunk) == chunk + chunk / 2 - PAGE_SIZE);
    assert(next_read_size(chunk + chunk / 2, chunk) == chunk);
    assert(next_read_size(2 * chunk + PAGE_SIZE, chunk) == chunk);
    assert(next_read_size(MAX_CHUNK_SIZE + PAGE_SIZE, MAX_CHUNK_SIZE) == MAX_CHUNK_SIZE);
    test_transfer_topology({0,0,0,0,1,1,1,1,2,2,2,2});
    test_transfer_topology({0,0,0,1,1,1,2,2,2,3,3,3});
    test_transfer_topology({0,1,2,1,0,1,3});
    test_transfer_paths();
    test_claim_budget();
    test_adaptive_claims();
    setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", "", 1);
    unsetenv("INSTANTTENSOR_EXP_DISABLE_FILE_INTERLEAVE");
    BufferAllocator single_byte(MAX_TENSOR_ALIGNMENT, MAX_TENSOR_ALIGNMENT);
    assert(single_byte.allocate(0) == 0);
    assert(single_byte.available_bytes() == 0);
    assert(!single_byte.allocate(0));
    single_byte.release(0);
    assert(single_byte.empty() && single_byte.available_bytes() == MAX_TENSOR_ALIGNMENT);

    for (size_t capacity : {size_t(0), size_t(1), size_t(19)}) {
        bool rejected = false;
        try { BufferAllocator invalid(capacity, MAX_TENSOR_ALIGNMENT); }
        catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }
    BufferAllocator rounded(32, MAX_TENSOR_ALIGNMENT);
    assert(rounded.allocate(17) == 0);
    assert(rounded.available_bytes() == 0);
    assert(!rounded.allocate(1));
    rounded.release(0);
    assert(rounded.allocate(32) == 0);

    BufferAllocator best_fit(256, MAX_TENSOR_ALIGNMENT);
    for (auto [size, offset] : std::vector<std::pair<size_t, size_t>>{
             {64, 0}, {16, 64}, {32, 80}, {16, 112}, {32, 128}, {16, 160}, {80, 176}})
        assert(best_fit.allocate(size) == offset);
    best_fit.release(0);
    best_fit.release(80);
    best_fit.release(128);
    assert(best_fit.available_bytes() == 128);
    // Prefer the two 32-byte holes over the earlier 64-byte hole, with offset
    // breaking ties. A 17-byte request occupies the entire aligned 32-byte hole.
    assert(best_fit.allocate(17) == 80);
    assert(best_fit.allocate(32) == 128);
    assert(best_fit.allocate(48) == 0);
    assert(best_fit.allocate(16) == 48);
    assert(!best_fit.allocate(1));
    // Release the middle of two free neighbors, then coalesce the whole pool.
    best_fit.release(64);
    best_fit.release(112);
    best_fit.release(80);
    for (size_t offset : {0, 48, 128, 160, 176}) best_fit.release(offset);
    assert(best_fit.empty() && best_fit.available_bytes() == 256);
    assert(best_fit.allocate(256) == 0);

    BufferAllocator pool(4096, MAX_TENSOR_ALIGNMENT);
    assert(pool.allocate(3) == 0);
    assert(pool.allocate(16) == 16);
    pool.release(0);
    pool.release(16);
    assert(pool.empty());
    assert(pool.allocate(4096) == 0);
    assert(!pool.allocate(1));
    pool.release(0);
    std::mt19937 random(73);
    std::vector<std::pair<size_t,size_t>> allocations;
    for (int i = 0; i < 10000; ++i) {
        if (!allocations.empty() && random() % 2) {
            size_t j = random() % allocations.size();
            pool.release(allocations[j].first);
            allocations.erase(allocations.begin() + j);
        } else {
            size_t size = 1 + random() % 200;
            if (auto offset = pool.allocate(size)) {
                assert(*offset % MAX_TENSOR_ALIGNMENT == 0 && *offset + size <= 4096);
                for (auto [start, length] : allocations)
                    assert(*offset + size <= start || start + length <= *offset);
                allocations.emplace_back(*offset, size);
            }
        }
    }
    for (auto allocation : allocations) pool.release(allocation.first);
    assert(pool.allocate(4096) == 0);

    // Size-first gives loads [190, 210], target-count-first [220, 180].
    const std::vector<FusedTensor> size_first_inputs{{0,0,100,{0,1}}, {0,100,90,{0}}, {0,190,80,{1}},
                              {0,270,70,{0,1}}, {0,340,60,{0,1}}};
    assert((TensorTaskPool::estimate_load_bytes(size_first_inputs, 3) == std::vector<size_t>{190, 210, 0}));
    TensorTaskPool size_first(size_first_inputs, 3);
    assert(claim_one(size_first, 0) == 0);
    assert(claim_one(size_first, 0) == 1);
    assert(claim_one(size_first, 1) == 2);
    assert(claim_one(size_first, 1) == 3);
    assert(claim_one(size_first, 1) == 4);
    assert(claim_one(size_first, 0) == -1);
    assert(claim_one(size_first, 1) == -1);
    assert(claim_one(size_first, 2) == -1);

    // Target-count-first gives [180, 220], size-first [100, 300].
    std::vector<FusedTensor> preassigned_tensors{
        {0,0,100,{0}}, {0,100,90,{1}}, {0,190,80,{0,1}}, {0,270,70,{1}}, {0,340,60,{1}}};
    assert((TensorTaskPool::estimate_load_bytes(preassigned_tensors, 2) == std::vector<size_t>{180, 220}));
    TensorTaskPool target_count_first(preassigned_tensors, 2);
    assert(claim_one(target_count_first, 0) == 0); // Assigned tasks follow descending size.
    assert(claim_one(target_count_first, 0) == 2);
    assert(claim_one(target_count_first, 1) == 1);
    assert(claim_one(target_count_first, 1) == 3);
    assert(claim_one(target_count_first, 1) == 4);
    assert(claim_one(target_count_first, 0) == -1);
    assert(claim_one(target_count_first, 1) == -1);

    TensorTaskPool stolen_assignment(preassigned_tensors, 2);
    assert(claim_one(stolen_assignment, 1) == 1);
    assert(claim_one(stolen_assignment, 1) == 3); // Own smaller tasks precede an eligible steal.
    assert(claim_one(stolen_assignment, 1) == 4);
    assert(claim_one(stolen_assignment, 1) == 2);
    assert(claim_one(stolen_assignment, 1) == -1);
    assert(claim_one(stolen_assignment, 0) == 0);
    assert(claim_one(stolen_assignment, 0) == -1); // Tensor 2 was stolen.

    // Both plans tie. Assigned work precedes steals, which follow size order.
    const std::vector<FusedTensor> steals_inputs{{0,0,100,{0,1}}, {0,100,70,{0,1}},
                           {0,170,60,{0,1}}, {0,230,50,{0,1}}};
    TensorTaskPool steals(steals_inputs, 2);
    for (int64_t tensor_id : {1, 2, 0, 3}) assert(claim_one(steals, 1) == tensor_id);
    assert(claim_one(steals, 0) == -1);
    assert(claim_one(steals, 1) == -1);

    const std::vector<FusedTensor> zero_tensors_inputs{{0,0,999,{}}, {0,999,0,{0,1}}, {0,999,0,{0,1}}};
    TensorTaskPool zero_tensors(zero_tensors_inputs, 2);
    assert(claim_one(zero_tensors, 1) == 1); // Stable ID order, even for zero-byte steals.
    assert(claim_one(zero_tensors, 0) == 2);
    assert(claim_one(zero_tensors, 0) == -1);
    assert(claim_one(zero_tensors, 1) == -1);

    // All zero-byte tasks are preassigned to rank 0. Rank 1 skips its
    // ineligible prefix and steals task 1. Rank 0 then removes task 2,
    // the next entry at rank 1's cursor, before rank 1 resumes.
    const std::vector<FusedTensor> cursor_inputs{
        {0,0,0,{0}}, {0,0,0,{0,1}}, {0,0,0,{0,1}}, {0,0,0,{0,1}}};
    TensorTaskPool alternating_claims(cursor_inputs, 2);
    assert(claim_one(alternating_claims, 1) == 1);
    assert(claim_one(alternating_claims, 0) == 0);
    assert(claim_one(alternating_claims, 0) == 2);
    assert(claim_one(alternating_claims, 1) == 3);
    assert(claim_one(alternating_claims, 0) == -1);
    assert(claim_one(alternating_claims, 1) == -1);

    const std::vector<FusedTensor> no_tensors;
    TensorTaskPool empty_tasks(no_tensors, 2);
    assert(claim_one(empty_tasks, 0) == -1);
    assert(claim_one(empty_tasks, 1) == -1);

    std::vector<FusedTensor> naive_tensors{
        {0,0,1000,{}}, {0,1000,100,{0,1}}, {0,1100,90,{1}},
        {0,1190,80,{0,1}}, {0,1270,80,{0,1}}, {0,1350,0,{0,1}}, {0,1350,200,{2}}};
    setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", "SIZE", 1);
    TensorTaskPool naive_size(naive_tensors, 3);
    assert(claim_one(naive_size, 1) == 1);
    assert(claim_one(naive_size, 1) == 2);
    assert(claim_one(naive_size, 1) == 3);
    assert(claim_one(naive_size, 0) == 4);
    assert(claim_one(naive_size, 1) == 5);
    assert(claim_one(naive_size, 1) == -1);
    assert(claim_one(naive_size, 0) == -1);
    assert(claim_one(naive_size, 2) == 6);
    assert(claim_one(naive_size, 2) == -1);

    setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", "TARGET_COUNT", 1);
    TensorTaskPool naive_target_count(naive_tensors, 3);
    for (int64_t tensor_id : {2, 1, 3, 4, 5}) assert(claim_one(naive_target_count, 1) == tensor_id);
    assert(claim_one(naive_target_count, 0) == -1);
    assert(claim_one(naive_target_count, 1) == -1);
    assert(claim_one(naive_target_count, 2) == 6);
    assert(claim_one(naive_target_count, 2) == -1);
    TensorTaskPool naive_empty(no_tensors, 2);
    assert(claim_one(naive_empty, 0) == -1);
    assert(claim_one(naive_empty, 1) == -1);

    // Rank 0 skips tensor 0 in the shared order [5, 0, 3, 1, 4, 2].
    // Its private list has two tensors per file in the smaller bucket.
    std::vector<FusedTensor> filtered_files{
        {0,0,10,{1}}, {0,10,10,{0}}, {0,20,10,{0}}, {1,0,10,{0}}, {1,10,10,{0}}, {1,20,20,{0}}};
    for (const char* policy : {"", "SIZE", "TARGET_COUNT"}) {
        setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", policy, 1);
        TensorTaskPool interleaved(filtered_files, 2);
        auto expected = *policy ? std::vector<int64_t>{5, 3, 1, 4, 2} : std::vector<int64_t>{5, 1, 3, 2, 4};
        for (int64_t id : expected) assert(claim_one(interleaved, 0) == id);
        assert(claim_one(interleaved, 0) == -1);
        assert(claim_one(interleaved, 1) == 0);
        assert(claim_one(interleaved, 1) == -1);
    }

    // The two-target group interleaves files in a 1:2 ratio.
    // The one-target tensor takes priority despite being smaller.
    setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", "TARGET_COUNT", 1);
    const std::vector<FusedTensor> count_interleaved_inputs{{0,0,10,{1}}, {0,10,10,{0,1}},
        {1,0,10,{0,1}}, {1,10,10,{0,1}}, {2,0,1,{0}}};
    TensorTaskPool count_interleaved(count_interleaved_inputs, 2);
    for (int64_t id : {4, 2, 1, 3}) assert(claim_one(count_interleaved, 0) == id);
    assert(claim_one(count_interleaved, 0) == -1);
    assert(claim_one(count_interleaved, 1) == 0);
    assert(claim_one(count_interleaved, 1) == -1);

    // Reassign equal-size, equal-target tensors by file while retaining quotas.
    // The shared rotation skips tasks already claimed from the private list.
    unsetenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY");
    const std::vector<FusedTensor> assigned_interleaved_inputs{{0,0,10,{0,1}}, {0,10,10,{0,1}},
        {0,20,10,{0,1}}, {0,30,10,{0,1}}, {1,0,10,{0,1}}, {1,10,10,{0,1}},
        {2,0,10,{0,1}}, {2,10,10,{0,1}}};
    TensorTaskPool assigned_interleaved(assigned_interleaved_inputs, 2);
    for (int64_t id : {0, 4, 6, 2, 1, 5, 7, 3}) assert(claim_one(assigned_interleaved, 0) == id);
    assert(claim_one(assigned_interleaved, 0) == -1);
    assert(claim_one(assigned_interleaved, 1) == -1);

    // Rank 1's forced 20-byte tensor makes the shared-group quotas [3, 1].
    // File 1 has three tensors, so it is assigned first. Rank 1 must leave
    // the rotation after one shared tensor; its zero-quota peers never enter.
    std::vector<FusedTensor> quota_tensors{
        {2,0,20,{1}}, {0,0,10,{0,1}}, {1,0,10,{0,1}},
        {1,10,10,{0,1}}, {1,20,10,{0,1}}, {3,0,10,{2}}};
    TensorTaskPool quota_interleaved(quota_tensors, 3);
    for (int64_t id : {2, 1, 4}) assert(claim_one(quota_interleaved, 0) == id);
    for (int64_t id : {0, 3}) assert(claim_one(quota_interleaved, 1) == id);
    assert(claim_one(quota_interleaved, 2) == 5);
    for (int rank = 0; rank < 3; ++rank) assert(claim_one(quota_interleaved, rank) == -1);

    // Spread the two minority-file tensors across the full ten-task bucket.
    std::vector<FusedTensor> uneven_files;
    for (size_t i = 0; i < 8; ++i) uneven_files.push_back({0, i * 10, 10, {0}});
    for (size_t i = 0; i < 2; ++i) uneven_files.push_back({1, i * 10, 10, {0}});
    for (const char* policy : {"", "SIZE", "TARGET_COUNT"}) {
        setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", policy, 1);
        TensorTaskPool proportional(uneven_files, 1);
        for (int64_t id : {0, 1, 8, 2, 3, 4, 5, 9, 6, 7}) assert(claim_one(proportional, 0) == id);
        assert(claim_one(proportional, 0) == -1);
    }

    // Unequal sizes rotate within [8,16), but 16 and 7 belong to other buckets.
    // Both private and shared lists use the same size buckets.
    std::vector<FusedTensor> bucket_tensors{
        {0,0,15,{0}}, {0,15,14,{0}}, {0,29,8,{0}}, {0,37,7,{0}},
        {0,44,0,{0}}, {1,0,13,{0}}, {1,13,9,{0}}, {1,22,4,{0}},
        {1,26,0,{0}}, {2,0,16,{0}}, {2,16,1,{0}}};
    for (const char* policy : {"", "SIZE", "TARGET_COUNT"}) {
        setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", policy, 1);
        TensorTaskPool bucket_interleaved(bucket_tensors, 1);
        for (int64_t id : {9, 0, 5, 1, 6, 2, 3, 7, 10, 4, 8})
            assert(claim_one(bucket_interleaved, 0) == id);
        assert(claim_one(bucket_interleaved, 0) == -1);
    }
    unsetenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY");

    setenv("INSTANTTENSOR_EXP_DISABLE_FILE_INTERLEAVE", "1", 1);
    TensorTaskPool original_quotas(quota_tensors, 3);
    for (int64_t id : {1, 2, 3}) assert(claim_one(original_quotas, 0) == id);
    for (int64_t id : {0, 4}) assert(claim_one(original_quotas, 1) == id);
    assert(claim_one(original_quotas, 2) == 5);
    for (int rank = 0; rank < 3; ++rank) assert(claim_one(original_quotas, rank) == -1);
    TensorTaskPool no_interleave(bucket_tensors, 1);
    for (int64_t id : {9, 0, 1, 5, 6, 2, 3, 7, 10, 4, 8})
        assert(claim_one(no_interleave, 0) == id);
    assert(claim_one(no_interleave, 0) == -1);
    unsetenv("INSTANTTENSOR_EXP_DISABLE_FILE_INTERLEAVE");

    const std::vector<FusedTensor> empty_interleaved_inputs{{0,0,0,{0,1}}, {0,0,0,{0,1}},
        {1,0,0,{0,1}}, {1,0,0,{0,1}}, {2,0,0,{0,1}}};
    TensorTaskPool empty_interleaved(empty_interleaved_inputs, 2);
    for (int64_t id : {0, 2, 4, 1, 3}) assert(claim_one(empty_interleaved, 1) == id);
    assert(claim_one(empty_interleaved, 0) == -1);
    assert(claim_one(empty_interleaved, 1) == -1);

    setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", "INVALID", 1);
    bool invalid_mode_rejected = false;
    try { TensorTaskPool invalid_mode(no_tensors, 2); }
    catch (const std::invalid_argument&) { invalid_mode_rejected = true; }
    assert(invalid_mode_rejected);
    unsetenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY");

    MessageSequencer single_comm(3, 1);
    for (int i = 0; i < 12; ++i) assert(single_comm.allocate(i % 3, (i + 1) % 3).comm_index == 0);

    // All 720 orders of a three-rank triangle. Later grants may arrive first;
    // execute only when both endpoint windows match their allocated sequence.
    std::vector<std::pair<int,int>> edges{{0,1},{1,0},{0,2},{2,0},{1,2},{2,1}};
    std::vector<int> order(6); std::iota(order.begin(), order.end(), 0);
    do {
        MessageSequencer allocator(3, TWO_SIDED_COMM_COUNT);
        std::vector<MessageSequence> msns;
        for (int i : order) {
            const auto [src, dst] = edges[i];
            const auto msn = allocator.allocate(src, dst);
            assert(msn.global == int64_t(msns.size()));
            assert(msn.comm_index == 0 || msn.comm_index == 1);
            // Reference implementation scans the full history for each candidate.
            int64_t last_conflict[] = {-1, -1};
            int64_t last_use[] = {-1, -1};
            for (auto previous : msns) {
                const auto [from, to] = edges[order[previous.global]];
                if (to == src || from == dst) last_conflict[previous.comm_index] = previous.global;
                last_use[previous.comm_index] = previous.global;
            }
            const auto score = [&](int comm) { return std::pair{last_conflict[comm], last_use[comm]}; };
            assert(msn.comm_index == (score(1) < score(0) ? 1 : 0));
            msns.push_back(msn);
        }
        int64_t current[3] = {}; bool done[6] = {}; int remaining = 6;
        while (remaining) {
            bool progress = false;
            for (int j = 5; j >= 0; --j) {
                auto [src,dst] = edges[order[j]];
                if (!done[j] && current[src] == msns[j].source && current[dst] == msns[j].destination) {
                    ++current[src]; ++current[dst]; done[j] = true; --remaining; progress = true;
                }
            }
            assert(progress);
        }
    } while (std::next_permutation(order.begin(), order.end()));

    Channel<size_t> channel;
    std::thread producer([&] { for (size_t i=0; i<100000; ++i) channel.push(i); });
    for (size_t i=0; i<100000; ++i) {
        size_t result;
        while (!channel.pop(result)) std::this_thread::yield();
        assert(result == i);
    }
    producer.join();
}
