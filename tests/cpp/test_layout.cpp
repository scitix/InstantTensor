#include <instant_tensor/pipeline/scheduling.hpp>
#include <instant_tensor/pipeline/channel.hpp>
#include <cassert>
#include <numeric>
#include <random>
#include <thread>
using namespace instanttensor;

int main() {
    BufferAllocator single_byte(1);
    assert(single_byte.allocate(0, 16) == 0);
    assert(!single_byte.allocate(0, 16));
    single_byte.release(0, 0);
    assert(single_byte.empty());

    BufferAllocator pool(4096);
    assert(pool.allocate(3, 1) == 0);
    assert(pool.allocate(16, 16) == 16);
    pool.release(0, 3);
    pool.release(16, 16);
    assert(pool.empty());
    assert(pool.allocate(4096, 4096) == 0);
    assert(!pool.allocate(1, 1));
    pool.release(0, 4096);
    std::mt19937 random(73);
    std::vector<std::pair<size_t,size_t>> allocations;
    for (int i = 0; i < 10000; ++i) {
        if (!allocations.empty() && random() % 2) {
            size_t j = random() % allocations.size();
            pool.release(allocations[j].first, allocations[j].second);
            allocations.erase(allocations.begin() + j);
        } else {
            size_t size = 1 + random() % 200, alignment = 1 << (random() % 7);
            if (auto offset = pool.allocate(size, alignment)) {
                assert(*offset % alignment == 0 && *offset + size <= 4096);
                for (auto [start, length] : allocations)
                    assert(*offset + size <= start || start + length <= *offset);
                allocations.emplace_back(*offset, size);
            }
        }
    }
    for (auto [offset, size] : allocations) pool.release(offset, size);
    assert(pool.allocate(4096, 1) == 0);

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
