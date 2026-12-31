#pragma once

#include <instant_tensor/tracing/control_trace.hpp>
#include <chrono>
#include <cstdint>
#include <deque>
#include <vector>

namespace instanttensor::tracing {

inline int64_t now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Only the owning pipeline thread appends to its log. Read after Loader::close.
struct Event {
    const char *kind;
    int64_t tensor_id; // Batch-level claim responses use -1.
    int64_t start, end, arg0, arg1, arg2;
    int64_t transfer_destination = -1;
};

struct alignas(CACHE_LINE_SIZE) Log {
    std::deque<Event> events;

    void mark(const char *kind, int64_t tensor_id, int64_t arg0 = 0, int64_t arg1 = 0, int64_t arg2 = 0,
              int64_t transfer_destination = -1) {
        this->events.push_back({kind, tensor_id, now(), 0, arg0, arg1, arg2, transfer_destination});
    }

    void span(const char *kind, int64_t tensor_id, int64_t start, int64_t end,
              int64_t arg0 = 0, int64_t arg1 = 0) {
        this->events.push_back({kind, tensor_id, start, end, arg0, arg1, 0});
    }
};

// The IO thread owns each slot until submission. A synchronous worker writes
// the execution interval before publishing the result back to the IO thread.
struct alignas(CACHE_LINE_SIZE) ReadTiming {
    int64_t submitted = 0, started = 0, finished = 0;
};

struct GPUOperation {
    size_t tensor_id;
    int64_t submitted, enqueued, start, stop, observed;
    // Copy offset and length, or peer rank and local transfer ID.
    int64_t arg0, arg1;
};

struct Recorder {
    explicit Recorder(size_t io_depth) : read_timings(io_depth) {}
    std::vector<ReadTiming> read_timings;
    Log io, device, coordinator;
    // Host and window registration can run concurrently on different workers.
    Log host_register, window_register;
    ControlTrace control;
    std::deque<GPUOperation> copy, transfer;
};

} // namespace instanttensor::tracing
