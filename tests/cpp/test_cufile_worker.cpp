#include <cassert>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <thread>

#include <instant_tensor/io/context.hpp>
#include "../../csrc/instant_tensor/io/backend.cpp"
#include "../../csrc/instant_tensor/io/cufile.cpp"

// This harness exercises the backend with CPU workers and a mocked cuFile API.
using namespace instanttensor;

struct ReadCase {
    vector<ssize_t> results;
    size_t index = 0;
    size_t completed = 0;
    std::thread::id caller;
    std::thread::id worker;
    std::atomic<bool> *release = nullptr;
    std::atomic<bool> *entered = nullptr;
};

ssize_t mock_read(CUfileHandle_t handle, void *buffer, size_t size,
                  off_t file_offset, off_t device_offset) {
    auto &test = *static_cast<ReadCase*>(handle);
    assert(std::this_thread::get_id() != test.caller);
    if (test.index == 0) {
        test.worker = std::this_thread::get_id();
    }
    if (test.entered) *test.entered = true;
    while (test.release && !test.release->load()) std::this_thread::yield();
    assert(test.worker == std::this_thread::get_id());
    assert(size == 10 - test.completed);
    assert(file_offset == static_cast<off_t>(4096 + test.completed));
    assert(device_offset == static_cast<off_t>(16 + test.completed));
    assert(test.index < test.results.size());
    ssize_t result = test.results[test.index++];
    if (result > 0 && static_cast<size_t>(result) <= size) {
        std::memset(static_cast<char*>(buffer) + device_offset, 42, result);
        test.completed += result;
    }
    errno = EIO;
    return result;
}

void check(vector<ssize_t> results, const string &expected_error = "", bool empty = false) {
    ReadCase test{std::move(results)};
    test.caller = std::this_thread::get_id();
    IOContext loader;
    loader.io_backend = make_cufile_backend(loader);
    auto& backend = static_cast<CuFileBackend&>(*loader.io_backend);
    backend.worker_threads = std::make_unique<ThreadPoolTaskExecutor>(1);
    char buffer[64] = {};
    loader.aligned_device_staging_buffer = buffer;
    loader.chunks.resize(1);
    Chunk chunk{};
    chunk.file_offset = 4096;
    chunk.staging_buffer_offset = 16;
    chunk.io_state.rank_file_offset = 4096;
    chunk.io_state.rank_size = empty ? 0 : 10;
    FileInfo file{};
    chunk.file_index = 1;
    backend.file_handles = {nullptr, &test};
    loader.chunks[0] = chunk;
    loader.chunks[0].io_state.io_request_id = 0;
    auto status = backend.start_read_chunk(0);
    string error;
    if (status == IOSubmitStatus::Submitted) {
        std::vector<IOCompletion> completed;
        while (completed.empty()) backend.poll(completed);
        if (completed[0].error) {
            try { std::rethrow_exception(completed[0].error); }
            catch (const std::runtime_error &e) { error = e.what(); }
        }
    }
    if (expected_error.empty()) {
        assert(error.empty());
    } else {
        assert(error.find(expected_error) != string::npos);
    }
    backend.worker_threads->join();
    ThreadPoolTaskExecutor::ResultItem remaining;
    assert(!backend.worker_threads->try_reap_any(remaining));
    assert(test.index == test.results.size());
    if (error.empty() && !empty) {
        for (size_t i = 16; i < 26; ++i) assert(buffer[i] == 42);
    }
}

int main() {
    cufile_binding::cuFileRead_fn = mock_read;
    check({3, 2, 5});
    check({10});
    check({3, 0}, "short read at EOF");
    check({3, -1}, "cuFileRead failed");
    check({3, -5}, "cuFile error code 5");
    check({11}, "invalid read length");
    check({}, "", true);
}
