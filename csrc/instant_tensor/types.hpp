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

using SingleThreadTaskExecutor = SingleWorkerFunctionExecutor<MAX_IO_DEPTH, MAX_IO_DEPTH>;
using ThreadPoolTaskExecutor = MultiWorkerFunctionExecutor<MAX_IO_DEPTH, MAX_IO_DEPTH>;

struct IOCompletion {
    int slot_id;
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
    HDFS,
};

struct BackendStatus {
    bool available;
    string reason;
    string warning;
};

inline bool is_valid_backend(Backend backend) {
    return backend >= Backend::AIO && backend <= Backend::HDFS;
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
        case Backend::HDFS: return "HDFS";
    }
    return "UNKNOWN";
}

struct Chunk {
    size_t aligned_size; // Page-aligned extent reserved in staging.
    size_t logical_size; // Bytes required from the file, clipped at EOF.
    size_t file_index;
    size_t file_offset;
    size_t staging_buffer_offset;
    size_t bytes_completed = 0;
};

struct HostBufferCacheEntry {
    static constexpr size_t registration_chunk_size = 64ULL << 20;
    void *ptr = nullptr;
    size_t size = 0;
    size_t registered_bytes = 0;

    void register_next_chunk();
    void release();
};

struct FileInfo {
    string filename;
    int fd;
    off_t size;
};

} // namespace instanttensor
