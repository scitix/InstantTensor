#pragma once

#include <atomic>
#include <any>
#include <cstdint>
#include <functional>
#include <instant_tensor/common.hpp>
#include <instant_tensor/dl_binding/cuda_binding.hpp>
#include <instant_tensor/dl_binding/nccl_binding.hpp>
#include <instant_tensor/executor/function_executor.hpp>

namespace instanttensor {

using namespace cuda_binding;
using namespace nccl_binding;

using chunk_id_t = ssize_t;

using SingleThreadTaskExecutor = SingleWorkerFunctionExecutor<MAX_IO_DEPTH, MAX_IO_DEPTH>;
using ThreadPoolTaskExecutor = MultiWorkerFunctionExecutor<MAX_IO_DEPTH, MAX_IO_DEPTH>;

struct IOCompletion {
    int request_id;
    std::exception_ptr error;
    bool retry = false;
};

enum class IOSubmitStatus {
    // Dispatched to the kernel/worker; completion will arrive through polling.
    Submitted,
    Retry,
    // The IO stage is complete; CUDA/NCCL still follows the normal pipeline.
    Completed,
};

// NOTE: edit 
enum Backend {
    AIO,
    AIO_BUFFERED,
    URING,
    URING_BUFFERED,
    CUFILE,
    MMAP,
    FGDS,
};

struct BackendStatus {
    bool available;
    string reason;
    string warning;
};

inline bool is_valid_backend(Backend backend) {
    return backend >= Backend::AIO && backend <= Backend::FGDS;
}

inline string backend_to_string(Backend backend) {
    switch(backend) {
        case Backend::AIO: return "AIO";
        case Backend::AIO_BUFFERED: return "AIO_BUFFERED";
        case Backend::URING: return "URING";
        case Backend::URING_BUFFERED: return "URING_BUFFERED";
        case Backend::CUFILE: return "CUFILE";
        case Backend::MMAP: return "MMAP";
        case Backend::FGDS: return "FGDS";
    }
    return "UNKNOWN";
}

struct ChunkIOState {
    int io_request_id;
    // Rank-local read range and staging window, fixed before submission and across retries.
    size_t rank_size;
    size_t rank_file_offset;
    size_t window_offset;
    size_t bytes_completed;

};

struct Chunk {
    size_t size; // size of the chunk in bytes
    size_t file_index;
    size_t file_offset;
    size_t staging_buffer_offset;
    ChunkIOState io_state;
};

struct HostBufferCacheEntry {
    void *ptr;
    size_t size;
    std::function<void(void*)> deleter;
};

struct FileInfo {
    string filename;
    int fd;
    off_t size;
};

} // namespace instanttensor
