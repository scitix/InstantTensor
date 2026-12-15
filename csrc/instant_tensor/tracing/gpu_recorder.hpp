#pragma once

#include <instant_tensor/dl_binding/cuda_binding.hpp>
#include <instant_tensor/tracing/recorder.hpp>
#include <limits>
#include <numeric>

namespace instanttensor::tracing {

// One instance per GPU stream. Timing events are recycled only after the
// pipeline has already observed completion, with no extra synchronization.
class GPURecorder {
    using Handle = cuda_binding::cudaEvent_t;
    using Elapsed = cuda_binding::cudaError_t (*)(float *, Handle, Handle);

    struct Timer {
        Handle event = nullptr;
        Timer() { CUDA_CHECK(cuda_binding::cudaEventCreateWithFlags(&this->event, cudaEventDefault)); }
        ~Timer() { cuda_binding::cudaEventDestroy_fn(this->event); }
        Timer(const Timer&) = delete;
        Timer& operator=(const Timer&) = delete;
    };

    struct Slot {
        Timer start, stop;
        GPUOperation operation{};
    };

    std::deque<GPUOperation> &log;
    cuda_binding::cudaStream_t stream;
    Elapsed elapsed;
    Timer origin;
    std::vector<Slot> slots;
    int64_t lower = std::numeric_limits<int64_t>::min();
    int64_t upper = std::numeric_limits<int64_t>::max();

    int64_t relative_ns(Handle event) const {
        float ms;
        CUDA_CHECK(this->elapsed(&ms, this->origin.event, event));
        return static_cast<int64_t>(ms * 1e6);
    }

public:
    GPURecorder(std::deque<GPUOperation> &log, cuda_binding::cudaStream_t stream, size_t depth)
        : log(log), stream(stream),
          elapsed(dl_binding_utils::resolve_required<Elapsed>(cuda_binding::lib_handle,
              {"cudaEventElapsedTime", "hipEventElapsedTime"})), slots(depth) {
        CUDA_CHECK(cuda_binding::cudaEventRecord(this->origin.event, this->stream));
    }

    void begin(size_t index, size_t tensor_id, int64_t arg0, int64_t arg1) {
        auto &slot = this->slots[index];
        slot.operation.tensor_id = tensor_id;
        slot.operation.arg0 = arg0;
        slot.operation.arg1 = arg1;
        slot.operation.submitted = now();
        CUDA_CHECK(cuda_binding::cudaEventRecord(slot.start.event, this->stream));
    }

    void end(size_t index) {
        auto &slot = this->slots[index];
        CUDA_CHECK(cuda_binding::cudaEventRecord(slot.stop.event, this->stream));
        slot.operation.enqueued = now();
    }

    void complete(size_t index) {
        auto &slot = this->slots[index];
        auto &op = slot.operation;
        op.observed = now();
        op.start = this->relative_ns(slot.start.event);
        op.stop = this->relative_ns(slot.stop.event);
        // Submission precedes device start; completion observation follows
        // device stop. Intersect those bounds to estimate the stream origin.
        this->lower = std::max(this->lower, op.submitted - op.start);
        this->upper = std::min(this->upper, op.observed - op.stop);
        this->log.push_back(op);
    }

    void finish() {
        // Shift all device events equally to preserve their gaps.
        auto offset = std::midpoint(this->lower, this->upper);
        for (auto &op : this->log) {
            op.start += offset;
            op.stop += offset;
        }
    }
};

} // namespace instanttensor::tracing
