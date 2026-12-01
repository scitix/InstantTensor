#pragma once
#include <instant_tensor/io/backend.hpp>

namespace instanttensor {

// Stable backend storage. Only the IO thread mutates/recycles request slots;
// staging memory survives until all reads and subsequent copies have completed.
struct IOContext {
    vector<FileInfo> file_info;
    vector<Chunk> chunks;
    int device_idx = -1;
    size_t io_alignment = PAGE_SIZE;
    size_t chunk_size = 0;
    size_t io_depth = 0;
    size_t staging_size = 0;
    Backend backend = Backend::AIO;
    void *host_staging_buffer = nullptr;
    void *aligned_device_staging_buffer = nullptr;
    HostBufferCacheEntry host_staging_buffer_entry{nullptr, 0, nullptr};
    unique_ptr<IOBackend> io_backend;
};

} // namespace instanttensor
