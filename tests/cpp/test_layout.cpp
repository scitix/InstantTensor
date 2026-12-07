#include <instant_tensor/pipeline/scheduling.hpp>
#include <instant_tensor/pipeline/channel.hpp>
#include <cassert>
#include <numeric>
#include <random>
#include <thread>
using namespace instanttensor;

int main() {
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

    std::vector<TensorInfo> tensors{{0,0,100,{0,1}}, {0,100,70,{0}}, {0,170,5,{1}}, {0,175,999,{}}};
    TensorTaskPool tasks(tensors, 2);
    assert(tasks.claim(0) == 1); // 70 > 100/2
    assert(tasks.claim(1) == 0);
    assert(tasks.claim(0) == -1);
    assert(tasks.claim(1) == 2);
    assert(tasks.claim(1) == -1);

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
