#include <instant_tensor/pipeline/scheduling.hpp>
#include <instant_tensor/pipeline/channel.hpp>
#include <cassert>
#include <numeric>
#include <random>
#include <thread>
using namespace instanttensor;

int main() {
    setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", "", 1);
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
    TensorTaskPool size_first({{0,0,100,{0,1}}, {0,100,90,{0}}, {0,190,80,{1}},
                              {0,270,70,{0,1}}, {0,340,60,{0,1}}}, 3);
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
    TensorTaskPool steals({{0,0,100,{0,1}}, {0,100,70,{0,1}},
                           {0,170,60,{0,1}}, {0,230,50,{0,1}}}, 2);
    for (int64_t tensor_id : {1, 2, 0, 3}) assert(steals.claim(1) == tensor_id);
    assert(steals.claim(0) == -1);
    assert(steals.claim(1) == -1);

    TensorTaskPool zero_tensors({{0,0,999,{}}, {0,999,0,{0,1}}, {0,999,0,{0,1}}}, 2);
    assert(zero_tensors.claim(1) == 1); // Stable ID order, even for zero-byte steals.
    assert(zero_tensors.claim(0) == 2);
    assert(zero_tensors.claim(0) == -1);
    assert(zero_tensors.claim(1) == -1);
    TensorTaskPool empty_tasks({}, 2);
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
    TensorTaskPool naive_empty({}, 2);
    assert(naive_empty.claim(0) == -1);
    assert(naive_empty.claim(1) == -1);

    // Filtering removes file 0's first tensor from rank 0's order. Interleave
    // again for that rank, while keeping the larger tensor ahead of this group.
    std::vector<TensorInfo> filtered_files{
        {0,0,10,{1}}, {0,10,10,{0}}, {1,0,10,{0}}, {1,10,10,{0}}, {1,20,20,{0}}};
    for (const char* policy : {"", "SIZE", "TARGET_COUNT"}) {
        setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", policy, 1);
        TensorTaskPool interleaved(filtered_files, 2);
        for (int64_t id : {4, 1, 2, 3}) assert(interleaved.claim(0) == id);
        assert(interleaved.claim(0) == -1);
        assert(interleaved.claim(1) == 0);
        assert(interleaved.claim(1) == -1);
    }

    // Target-count sorting must restore round robin within the two-target group.
    // The one-target tensor takes priority despite being smaller.
    setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", "TARGET_COUNT", 1);
    TensorTaskPool count_interleaved({{0,0,10,{1}}, {0,10,10,{0,1}},
        {1,0,10,{0,1}}, {1,10,10,{0,1}}, {2,0,1,{0}}}, 2);
    for (int64_t id : {4, 1, 2, 3}) assert(count_interleaved.claim(0) == id);
    assert(count_interleaved.claim(0) == -1);
    assert(count_interleaved.claim(1) == 0);
    assert(count_interleaved.claim(1) == -1);

    // Global round robin determines owners. Each rank then interleaves its own
    // assigned and stealable sections independently, keeping assigned work first.
    unsetenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY");
    TensorTaskPool assigned_interleaved({{0,0,10,{0,1}}, {0,10,10,{0,1}},
        {0,20,10,{0,1}}, {0,30,10,{0,1}}, {1,0,10,{0,1}}, {1,10,10,{0,1}},
        {2,0,10,{0,1}}, {2,10,10,{0,1}}}, 2);
    for (int64_t id : {0, 5, 6, 2, 1, 4, 7, 3}) assert(assigned_interleaved.claim(0) == id);
    assert(assigned_interleaved.claim(0) == -1);
    assert(assigned_interleaved.claim(1) == -1);

    TensorTaskPool empty_interleaved({{0,0,0,{0,1}}, {0,0,0,{0,1}},
        {1,0,0,{0,1}}, {1,0,0,{0,1}}, {2,0,0,{0,1}}}, 2);
    for (int64_t id : {0, 2, 4, 1, 3}) assert(empty_interleaved.claim(1) == id);
    assert(empty_interleaved.claim(0) == -1);
    assert(empty_interleaved.claim(1) == -1);

    setenv("INSTANTTENSOR_EXP_TENSOR_ASSIGN_POLICY", "INVALID", 1);
    bool invalid_mode_rejected = false;
    try { TensorTaskPool invalid_mode({}, 2); }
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
