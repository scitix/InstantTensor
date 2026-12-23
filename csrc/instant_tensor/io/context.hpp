#pragma once
#include <instant_tensor/io/backend.hpp>
#include <instant_tensor/tracing/recorder.hpp>

namespace instanttensor {

// Stable backend storage. Only the IO thread mutates/recycles request slots;
// staging memory survives until all reads and subsequent copies have completed.
struct IOContext {
    vector<FileInfo> file_info;
    vector<Chunk> chunks;
    int device_idx = -1;
    size_t chunk_size = 0;
    size_t io_depth = 0;
    size_t staging_size = 0; // Usable capacity for this loader. A cached allocation may be larger.
    Backend backend = Backend::AIO;
    void *aligned_device_staging_buffer = nullptr;
    HostBufferCacheEntry host_staging_buffer_entry{nullptr, 0, nullptr};
    unique_ptr<IOBackend> io_backend;
    // Non-owning view of Recorder::read_timings, indexed by the reusable IO slot.
    tracing::ReadTiming *read_timings = nullptr;
};

template<class F>
void WorkerIOBackend::submit_read(int slot_id, F read) {
    if (this->context.read_timings) [[unlikely]] {
        auto *read_timing = &this->context.read_timings[slot_id];
        this->worker_threads->submit(slot_id, [read_timing, read = std::move(read)]() {
            read_timing->started = tracing::now();
            read();
            read_timing->finished = tracing::now();
        });
    } else {
        this->worker_threads->submit(slot_id, std::move(read));
    }
}

} // namespace instanttensor
