#include <instant_tensor/pipeline/scheduling.hpp>
#include <instant_tensor/pipeline/channel.hpp>
#include <cassert>
#include <numeric>
#include <random>
#include <thread>
using namespace instanttensor;

int main() {
    setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", "", 1);
    unsetenv("INSTANTTENSOR_EXP_DISABLE_FILE_INTERLEAVE");
    BufferAllocator single_byte(TENSOR_ALIGNMENT, TENSOR_ALIGNMENT);
    assert(single_byte.allocate(0) == 0);
    assert(!single_byte.allocate(0));
    single_byte.release(0);
    assert(single_byte.empty());

    for (size_t capacity : {size_t(0), size_t(1), size_t(19)}) {
        bool rejected = false;
        try { BufferAllocator invalid(capacity, TENSOR_ALIGNMENT); }
        catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }
    BufferAllocator rounded(32, TENSOR_ALIGNMENT);
    assert(rounded.allocate(17) == 0);
    assert(!rounded.allocate(1));
    rounded.release(0);
    assert(rounded.allocate(32) == 0);

    BufferAllocator best_fit(256, TENSOR_ALIGNMENT);
    for (auto [size, offset] : std::vector<std::pair<size_t, size_t>>{
             {64, 0}, {16, 64}, {32, 80}, {16, 112}, {32, 128}, {16, 160}, {80, 176}})
        assert(best_fit.allocate(size) == offset);
    best_fit.release(0);
    best_fit.release(80);
    best_fit.release(128);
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
    assert(best_fit.empty());
    assert(best_fit.allocate(256) == 0);

    BufferAllocator pool(4096, TENSOR_ALIGNMENT);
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
                assert(*offset % TENSOR_ALIGNMENT == 0 && *offset + size <= 4096);
                for (auto [start, length] : allocations)
                    assert(*offset + size <= start || start + length <= *offset);
                allocations.emplace_back(*offset, size);
            }
        }
    }
    for (auto allocation : allocations) pool.release(allocation.first);
    assert(pool.allocate(4096) == 0);

    // Size-first gives loads [190, 210], target-count-first [220, 180].
    const std::vector<TensorInfo> size_first_inputs{{0,0,100,{0,1}}, {0,100,90,{0}}, {0,190,80,{1}},
                              {0,270,70,{0,1}}, {0,340,60,{0,1}}};
    TensorTaskPool size_first(size_first_inputs, 3);
    assert(size_first.claim(0) == 0);
    assert(size_first.claim(0) == 1);
    assert(size_first.claim(1) == 2);
    assert(size_first.claim(1) == 3);
    assert(size_first.claim(1) == 4);
    assert(size_first.claim(0) == -1);
    assert(size_first.claim(1) == -1);
    assert(size_first.claim(2) == -1);

    // Target-count-first gives [180, 220], size-first [100, 300].
    std::vector<TensorInfo> preassigned_tensors{
        {0,0,100,{0}}, {0,100,90,{1}}, {0,190,80,{0,1}}, {0,270,70,{1}}, {0,340,60,{1}}};
    TensorTaskPool target_count_first(preassigned_tensors, 2);
    assert(target_count_first.claim(0) == 0); // Assigned tasks follow descending size.
    assert(target_count_first.claim(0) == 2);
    assert(target_count_first.claim(1) == 1);
    assert(target_count_first.claim(1) == 3);
    assert(target_count_first.claim(1) == 4);
    assert(target_count_first.claim(0) == -1);
    assert(target_count_first.claim(1) == -1);

    TensorTaskPool stolen_assignment(preassigned_tensors, 2);
    assert(stolen_assignment.claim(1) == 1);
    assert(stolen_assignment.claim(1) == 3); // Own smaller tasks precede an eligible steal.
    assert(stolen_assignment.claim(1) == 4);
    assert(stolen_assignment.claim(1) == 2);
    assert(stolen_assignment.claim(1) == -1);
    assert(stolen_assignment.claim(0) == 0);
    assert(stolen_assignment.claim(0) == -1); // Tensor 2 was stolen.

    // Both plans tie. Assigned work precedes steals, which follow size order.
    const std::vector<TensorInfo> steals_inputs{{0,0,100,{0,1}}, {0,100,70,{0,1}},
                           {0,170,60,{0,1}}, {0,230,50,{0,1}}};
    TensorTaskPool steals(steals_inputs, 2);
    for (int64_t tensor_id : {1, 2, 0, 3}) assert(steals.claim(1) == tensor_id);
    assert(steals.claim(0) == -1);
    assert(steals.claim(1) == -1);

    const std::vector<TensorInfo> zero_tensors_inputs{{0,0,999,{}}, {0,999,0,{0,1}}, {0,999,0,{0,1}}};
    TensorTaskPool zero_tensors(zero_tensors_inputs, 2);
    assert(zero_tensors.claim(1) == 1); // Stable ID order, even for zero-byte steals.
    assert(zero_tensors.claim(0) == 2);
    assert(zero_tensors.claim(0) == -1);
    assert(zero_tensors.claim(1) == -1);

    // All zero-byte tasks are preassigned to rank 0. Rank 1 skips its
    // ineligible prefix and steals task 1. Rank 0 then removes task 2,
    // the next entry at rank 1's cursor, before rank 1 resumes.
    const std::vector<TensorInfo> cursor_inputs{
        {0,0,0,{0}}, {0,0,0,{0,1}}, {0,0,0,{0,1}}, {0,0,0,{0,1}}};
    TensorTaskPool alternating_claims(cursor_inputs, 2);
    assert(alternating_claims.claim(1) == 1);
    assert(alternating_claims.claim(0) == 0);
    assert(alternating_claims.claim(0) == 2);
    assert(alternating_claims.claim(1) == 3);
    assert(alternating_claims.claim(0) == -1);
    assert(alternating_claims.claim(1) == -1);

    const std::vector<TensorInfo> no_tensors;
    TensorTaskPool empty_tasks(no_tensors, 2);
    assert(empty_tasks.claim(0) == -1);
    assert(empty_tasks.claim(1) == -1);

    std::vector<TensorInfo> naive_tensors{
        {0,0,1000,{}}, {0,1000,100,{0,1}}, {0,1100,90,{1}},
        {0,1190,80,{0,1}}, {0,1270,80,{0,1}}, {0,1350,0,{0,1}}, {0,1350,200,{2}}};
    setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", "SIZE", 1);
    TensorTaskPool naive_size(naive_tensors, 3);
    assert(naive_size.claim(1) == 1);
    assert(naive_size.claim(1) == 2);
    assert(naive_size.claim(1) == 3);
    assert(naive_size.claim(0) == 4);
    assert(naive_size.claim(1) == 5);
    assert(naive_size.claim(1) == -1);
    assert(naive_size.claim(0) == -1);
    assert(naive_size.claim(2) == 6);
    assert(naive_size.claim(2) == -1);

    setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", "TARGET_COUNT", 1);
    TensorTaskPool naive_target_count(naive_tensors, 3);
    for (int64_t tensor_id : {2, 1, 3, 4, 5}) assert(naive_target_count.claim(1) == tensor_id);
    assert(naive_target_count.claim(0) == -1);
    assert(naive_target_count.claim(1) == -1);
    assert(naive_target_count.claim(2) == 6);
    assert(naive_target_count.claim(2) == -1);
    TensorTaskPool naive_empty(no_tensors, 2);
    assert(naive_empty.claim(0) == -1);
    assert(naive_empty.claim(1) == -1);

    // Rank 0 skips tensor 0 in the shared order [5, 0, 3, 1, 4, 2].
    // Its private list has two tensors per file in the smaller bucket.
    std::vector<TensorInfo> filtered_files{
        {0,0,10,{1}}, {0,10,10,{0}}, {0,20,10,{0}}, {1,0,10,{0}}, {1,10,10,{0}}, {1,20,20,{0}}};
    for (const char* policy : {"", "SIZE", "TARGET_COUNT"}) {
        setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", policy, 1);
        TensorTaskPool interleaved(filtered_files, 2);
        auto expected = *policy ? std::vector<int64_t>{5, 3, 1, 4, 2} : std::vector<int64_t>{5, 1, 3, 2, 4};
        for (int64_t id : expected) assert(interleaved.claim(0) == id);
        assert(interleaved.claim(0) == -1);
        assert(interleaved.claim(1) == 0);
        assert(interleaved.claim(1) == -1);
    }

    // The two-target group interleaves files in a 1:2 ratio.
    // The one-target tensor takes priority despite being smaller.
    setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", "TARGET_COUNT", 1);
    const std::vector<TensorInfo> count_interleaved_inputs{{0,0,10,{1}}, {0,10,10,{0,1}},
        {1,0,10,{0,1}}, {1,10,10,{0,1}}, {2,0,1,{0}}};
    TensorTaskPool count_interleaved(count_interleaved_inputs, 2);
    for (int64_t id : {4, 2, 1, 3}) assert(count_interleaved.claim(0) == id);
    assert(count_interleaved.claim(0) == -1);
    assert(count_interleaved.claim(1) == 0);
    assert(count_interleaved.claim(1) == -1);

    // Reassign equal-size, equal-target tensors by file while retaining quotas.
    // The shared rotation skips tasks already claimed from the private list.
    unsetenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY");
    const std::vector<TensorInfo> assigned_interleaved_inputs{{0,0,10,{0,1}}, {0,10,10,{0,1}},
        {0,20,10,{0,1}}, {0,30,10,{0,1}}, {1,0,10,{0,1}}, {1,10,10,{0,1}},
        {2,0,10,{0,1}}, {2,10,10,{0,1}}};
    TensorTaskPool assigned_interleaved(assigned_interleaved_inputs, 2);
    for (int64_t id : {0, 4, 6, 2, 1, 5, 7, 3}) assert(assigned_interleaved.claim(0) == id);
    assert(assigned_interleaved.claim(0) == -1);
    assert(assigned_interleaved.claim(1) == -1);

    // Rank 1's forced 20-byte tensor makes the shared-group quotas [3, 1].
    // File 1 has three tensors, so it is assigned first. Rank 1 must leave
    // the rotation after one shared tensor; its zero-quota peers never enter.
    std::vector<TensorInfo> quota_tensors{
        {2,0,20,{1}}, {0,0,10,{0,1}}, {1,0,10,{0,1}},
        {1,10,10,{0,1}}, {1,20,10,{0,1}}, {3,0,10,{2}}};
    TensorTaskPool quota_interleaved(quota_tensors, 3);
    for (int64_t id : {2, 1, 4}) assert(quota_interleaved.claim(0) == id);
    for (int64_t id : {0, 3}) assert(quota_interleaved.claim(1) == id);
    assert(quota_interleaved.claim(2) == 5);
    for (int rank = 0; rank < 3; ++rank) assert(quota_interleaved.claim(rank) == -1);

    // Spread the two minority-file tensors across the full ten-task bucket.
    std::vector<TensorInfo> uneven_files;
    for (size_t i = 0; i < 8; ++i) uneven_files.push_back({0, i * 10, 10, {0}});
    for (size_t i = 0; i < 2; ++i) uneven_files.push_back({1, i * 10, 10, {0}});
    for (const char* policy : {"", "SIZE", "TARGET_COUNT"}) {
        setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", policy, 1);
        TensorTaskPool proportional(uneven_files, 1);
        for (int64_t id : {0, 1, 8, 2, 3, 4, 5, 9, 6, 7}) assert(proportional.claim(0) == id);
        assert(proportional.claim(0) == -1);
    }

    // Unequal sizes rotate within [8,16), but 16 and 7 belong to other buckets.
    // Both private and shared lists use the same size buckets.
    std::vector<TensorInfo> bucket_tensors{
        {0,0,15,{0}}, {0,15,14,{0}}, {0,29,8,{0}}, {0,37,7,{0}},
        {0,44,0,{0}}, {1,0,13,{0}}, {1,13,9,{0}}, {1,22,4,{0}},
        {1,26,0,{0}}, {2,0,16,{0}}, {2,16,1,{0}}};
    for (const char* policy : {"", "SIZE", "TARGET_COUNT"}) {
        setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", policy, 1);
        TensorTaskPool bucket_interleaved(bucket_tensors, 1);
        for (int64_t id : {9, 0, 5, 1, 6, 2, 3, 7, 10, 4, 8})
            assert(bucket_interleaved.claim(0) == id);
        assert(bucket_interleaved.claim(0) == -1);
    }
    unsetenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY");

    setenv("INSTANTTENSOR_EXP_DISABLE_FILE_INTERLEAVE", "1", 1);
    TensorTaskPool original_quotas(quota_tensors, 3);
    for (int64_t id : {1, 2, 3}) assert(original_quotas.claim(0) == id);
    for (int64_t id : {0, 4}) assert(original_quotas.claim(1) == id);
    assert(original_quotas.claim(2) == 5);
    for (int rank = 0; rank < 3; ++rank) assert(original_quotas.claim(rank) == -1);
    TensorTaskPool no_interleave(bucket_tensors, 1);
    for (int64_t id : {9, 0, 1, 5, 6, 2, 3, 7, 10, 4, 8})
        assert(no_interleave.claim(0) == id);
    assert(no_interleave.claim(0) == -1);
    unsetenv("INSTANTTENSOR_EXP_DISABLE_FILE_INTERLEAVE");

    const std::vector<TensorInfo> empty_interleaved_inputs{{0,0,0,{0,1}}, {0,0,0,{0,1}},
        {1,0,0,{0,1}}, {1,0,0,{0,1}}, {2,0,0,{0,1}}};
    TensorTaskPool empty_interleaved(empty_interleaved_inputs, 2);
    for (int64_t id : {0, 2, 4, 1, 3}) assert(empty_interleaved.claim(1) == id);
    assert(empty_interleaved.claim(0) == -1);
    assert(empty_interleaved.claim(1) == -1);

    setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", "INVALID", 1);
    bool invalid_mode_rejected = false;
    try { TensorTaskPool invalid_mode(no_tensors, 2); }
    catch (const std::invalid_argument&) { invalid_mode_rejected = true; }
    assert(invalid_mode_rejected);
    unsetenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY");

    // All 720 orders of a three-rank triangle. Later grants may arrive first;
    // execute only when both endpoint windows match their allocated sequence.
    std::vector<std::pair<int,int>> edges{{0,1},{1,0},{0,2},{2,0},{1,2},{2,1}};
    std::vector<int> order(6); std::iota(order.begin(), order.end(), 0);
    do {
        MessageSequencer allocator(3);
        std::vector<MessageSequence> msns;
        for (int i : order) msns.push_back(allocator.allocate(edges[i].first, edges[i].second));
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
