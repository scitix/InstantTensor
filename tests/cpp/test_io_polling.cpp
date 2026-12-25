#include <cassert>
#include <atomic>
#include <cmath>
#include <deque>
#include <mutex>
#include <instant_tensor/io/context.hpp>
#include <liburing.h>
#include <libaio.h>
#include <unistd.h>

using namespace instanttensor;

namespace {
struct Read {
    int slot_id;
    size_t offset;
    size_t size;
    void* buffer;
    unsigned flags;
};
std::deque<std::pair<int, int>> events;
std::deque<int> read_results;
std::deque<int> submit_results;
std::vector<Read> reads;
std::function<void(const Read&)> check_submission;
std::mutex mock_mutex;
std::atomic<bool> block_submit{false}, submit_entered{false};
std::atomic<int> destroys{0};
int poll_error = 0;
int polls = 0;
int sqes = 0;
io_uring_sqe sqe{};
io_uring_cqe cqe{};
io_uring_cqe batch_cqes[MAX_IO_DEPTH];
int batch_peeks = 0, batch_advances = 0;
bool empty_batch_once = false;

int submit(Read read) {
    if (check_submission) check_submission(read);
    int result = 1;
    {
        std::lock_guard<std::mutex> lock(mock_mutex);
        reads.push_back(read);
        if (!submit_results.empty()) {
            result = submit_results.front();
            submit_results.pop_front();
        }
        if (result == 1) {
            assert(!read_results.empty());
            events.emplace_back(read.slot_id, read_results.front());
            read_results.pop_front();
        }
    }
    submit_entered = true;
    while (block_submit) std::this_thread::yield();
    return result;
}

int mock_io_submit(io_context_t, long count, iocb** blocks) {
    assert(count == 1);
    auto& cb = *blocks[0];
    return submit({static_cast<int>(reinterpret_cast<uintptr_t>(cb.data)),
                   static_cast<size_t>(cb.u.c.offset), static_cast<size_t>(cb.u.c.nbytes),
                   cb.u.c.buf, 0});
}
int mock_io_getevents(io_context_t, long min, long max, io_event* output, timespec* timeout) {
    assert(min == 0 && timeout->tv_sec == 0 && timeout->tv_nsec == 0);
    ++polls;
    if (poll_error) return std::exchange(poll_error, 0);
    std::lock_guard<std::mutex> lock(mock_mutex);
    int count = 0;
    while (!events.empty() && count < max) {
        output[count] = {};
        output[count].data = reinterpret_cast<void*>(static_cast<uintptr_t>(events.front().first));
        output[count].res = events.front().second;
        events.pop_front();
        ++count;
    }
    return count;
}
int mock_io_setup(unsigned, io_context_t*) { return 0; }
int mock_io_destroy(io_context_t) { ++destroys; events.clear(); return 0; }
io_uring_sqe* mock_get_sqe(io_uring*) { ++sqes; sqe = {}; return &sqe; }
int mock_uring_submit(io_uring*) {
    return submit({static_cast<int>(sqe.user_data), sqe.off, sqe.len,
                   reinterpret_cast<void*>(sqe.addr), sqe.flags});
}
int mock_peek(io_uring*, io_uring_cqe** output) {
    ++polls;
    if (poll_error) return std::exchange(poll_error, 0);
    if (events.empty()) return -EAGAIN;
    cqe = {};
    cqe.user_data = events.front().first;
    cqe.res = events.front().second;
    *output = &cqe;
    return 0;
}
void mock_seen(io_uring*, io_uring_cqe*) { assert(!events.empty()); events.pop_front(); }
unsigned mock_peek_batch(io_uring*, io_uring_cqe** output, unsigned count) {
    ++polls;
    ++batch_peeks;
    // The batch API returns a count, not a negative errno.
    if (poll_error || std::exchange(empty_batch_once, false)) return 0;
    count = std::min(count, static_cast<unsigned>(events.size()));
    for (unsigned i = 0; i < count; ++i) {
        batch_cqes[i] = {};
        batch_cqes[i].user_data = events[i].first;
        batch_cqes[i].res = events[i].second;
        output[i] = &batch_cqes[i];
    }
    return count;
}
void mock_cq_advance(io_uring*, unsigned count) {
    ++batch_advances;
    assert(count <= events.size());
    for (unsigned i = 0; i < count; ++i) {
        events.pop_front();
        batch_cqes[i].user_data = static_cast<uint64_t>(-1);
    }
}
void mock_exit(io_uring*) { assert(events.empty()); ++destroys; }
int mock_unregister(io_uring*) { assert(events.empty()); return 0; }
}

// Interpose only system interfaces; scheduling, read accounting, and drain are production code.
#define io_submit mock_io_submit
#define io_getevents mock_io_getevents
#define io_setup mock_io_setup
#define io_destroy mock_io_destroy
#define io_uring_get_sqe mock_get_sqe
#define io_uring_submit mock_uring_submit
#define io_uring_peek_cqe mock_peek
#define io_uring_peek_batch_cqe mock_peek_batch
#define io_uring_cq_advance mock_cq_advance
#define io_uring_wait_cqe mock_peek
#define io_uring_cqe_seen mock_seen
#define io_uring_queue_exit mock_exit
#define io_uring_unregister_buffers mock_unregister
#define io_uring_unregister_files mock_unregister
#include "../../csrc/instant_tensor/io/backend.cpp"
#include "../../csrc/instant_tensor/io/aio.cpp"
#include "../../csrc/instant_tensor/io/uring.cpp"
#include "../../csrc/instant_tensor/io/mmap.cpp"
#include "../../csrc/instant_tensor/io/cufile.cpp"
#include "../../csrc/instant_tensor/io/fgds.cpp"
#include "../../csrc/instant_tensor/io/hdfs.cpp"

namespace {
void reset() {
    events.clear(); read_results.clear(); submit_results.clear(); reads.clear();
    check_submission = {};
    poll_error = polls = sqes = 0;
    batch_peeks = batch_advances = 0;
    empty_batch_once = false;
    destroys = 0; block_submit = false; submit_entered = false;
}

void check_read(bool aio, std::deque<int> results, size_t logical,
                bool expect_error = false, std::deque<int> submissions = {}) {
    reset(); read_results = std::move(results); submit_results = std::move(submissions);
    IOContext context;
    context.backend = aio ? Backend::AIO : Backend::URING;
    context.io_depth = 4; context.chunk_size = 4 * PAGE_SIZE;
    std::vector<char> memory(16 * PAGE_SIZE);
    context.host_staging_buffer_entry = {memory.data(), memory.size()};
    context.file_info.push_back({"unused", -1, static_cast<off_t>(memory.size())});
    context.chunks.resize(4);
    auto &chunk = context.chunks[2];
    chunk.file_offset = 4 * PAGE_SIZE;
    chunk.aligned_size = ROUND_UP(logical, PAGE_SIZE);
    chunk.logical_size = logical;
    chunk.staging_buffer_offset = 8 * PAGE_SIZE;
    if (aio) {
        auto backend = std::make_unique<AIOBackend>(context);
        backend->aio_context_initialized = true;
        backend->aio_iocbs.resize(4);
        for (auto &cb : backend->aio_iocbs) backend->aio_iocb_ptrs.push_back(&cb);
        backend->aio_events.resize(4);
        backend->init_threads();
        context.io_backend = std::move(backend);
    } else {
        auto backend = std::make_unique<UringBackend>(context);
        backend->uring_register_file = backend->uring_register_buffer = false;
        backend->uring_context_initialized = true;
        context.io_backend = std::move(backend);
    }
    check_submission = [&](const Read &read) {
        assert(read.slot_id == 2 && read.offset % PAGE_SIZE == 0 && read.size % PAGE_SIZE == 0);
        size_t tail = ROUND_DOWN(chunk.bytes_completed, PAGE_SIZE);
        assert(read.size == chunk.aligned_size - tail);
        if (!aio) assert(bool(read.flags & IOSQE_ASYNC) == (logical % PAGE_SIZE != 0));
        assert(read.offset == 4 * PAGE_SIZE + tail && read.buffer == memory.data() + 8 * PAGE_SIZE + tail);
    };
    bool retry = true, done = false, failed = false;
    while (!done) {
        if (retry) {
            auto status = context.io_backend->start_read_chunk(2);
            retry = status == IOSubmitStatus::Retry;
            done = status == IOSubmitStatus::Completed;
        }
        std::vector<IOCompletion> completed;
        context.io_backend->poll(completed);
        for (const auto &completion : completed) {
            assert(completion.slot_id == 2);
            retry = completion.retry;
            failed = bool(completion.error);
            done = !retry;
        }
        std::this_thread::yield();
    }
    context.io_backend->destroy_threads();
    context.io_backend->abort();
    assert(failed == expect_error);
    assert(read_results.empty() && submit_results.empty());
    assert(events.empty());
    if (!failed) assert(chunk.bytes_completed == logical);
}

void check_worker_poll_and_drain() {
    IOContext context;
    context.io_backend = make_mmap_backend(context);
    auto &backend = static_cast<MmapBackend&>(*context.io_backend);
    backend.worker_threads = std::make_unique<ThreadPoolTaskExecutor>(2);
    std::atomic<bool> entered{false}, release{false}, finished{false};
    backend.worker_threads->submit(0, [&] {
        entered = true;
        while (!release) std::this_thread::yield();
        finished = true;
    });
    while (!entered) std::this_thread::yield();
    backend.worker_threads->submit(1, [] { throw std::runtime_error("injected"); });
    std::vector<IOCompletion> completed;
    while (completed.empty()) backend.poll(completed);
    assert(completed.size() == 1 && completed[0].slot_id == 1 && completed[0].error);
    std::thread drain([&] { backend.abort(); assert(finished); });
    assert(!finished);
    release = true;
    drain.join();
    completed.clear(); backend.poll(completed);
    assert(completed.size() == 1 && completed[0].slot_id == 0);
}
}

#include "io_backend_cases.hpp"

int main() {
    check_worker_device_setup();
    check_backend_factory();
    check_worker_poll_and_drain();
    check_fgds_backend();
    check_hdfs_backend();
    const int page = static_cast<int>(PAGE_SIZE);
    for (bool aio : {true, false}) {
        check_read(aio, {2 * page}, 2 * page);
        check_read(aio, {page, page}, 2 * page);
        check_read(aio, {page + 904, page}, 2 * page);
        check_read(aio, {-EAGAIN, -EINTR, 2 * page}, 2 * page);
        check_read(aio, {2 * page}, 2 * page, false, {0, -EAGAIN, -EINTR, 1});
        check_read(aio, {17}, 17, false, {0, -EAGAIN, -EINTR, 1});
        check_read(aio, {page, 17}, page + 17);
        check_read(aio, {page + 3, 17}, page + 17);
        check_read(aio, {page}, 17); // The aligned final page can exceed the logical range.
        check_read(aio, {page + 904, 100, page}, 2 * page);
        check_read(aio, {page + 904, 0}, 2 * page, true);
        check_read(aio, {0}, 2 * page, true);
        check_read(aio, {-EIO}, 17, true);
        check_read(aio, {}, 0);
    }
}
