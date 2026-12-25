#include <instant_tensor/io/context.hpp>
#include <cerrno>
#include <cstring>

namespace instanttensor {

void cleanup_cufile();
void cleanup_mmap();
void cleanup_hdfs();

void cleanup_io_backends() {
    cleanup_cufile();
    cleanup_mmap();
    cleanup_hdfs();
}

std::unique_ptr<IOBackend> make_io_backend(Backend backend, IOContext &context) {
    switch (backend) {
        case Backend::AIO:
        case Backend::AIO_BUFFERED: return make_aio_backend(context);
        case Backend::URING:
        case Backend::URING_BUFFERED: return make_uring_backend(context);
        case Backend::MMAP: return make_mmap_backend(context);
        case Backend::CUFILE: return make_cufile_backend(context);
        case Backend::FGDS: return make_fgds_backend(context);
        case Backend::HDFS: return make_hdfs_backend(context);
        default: throw std::invalid_argument("Unsupported backend: " + std::to_string(backend));
    }
}

void WorkerIOBackend::init_threads() {
    this->worker_threads = std::make_unique<ThreadPoolTaskExecutor>(this->context.io_depth,
        [this]() {
            this->init_worker();
            return std::make_unique<FunctionWorkerDriver>();
        });
}

void WorkerIOBackend::destroy_threads() {
    if (this->worker_threads) this->worker_threads->join();
}

void WorkerIOBackend::poll(std::vector<IOCompletion> &completed) {
    if (!this->worker_threads) return;
    ThreadPoolTaskExecutor::ResultItem result;
    while (this->worker_threads->try_reap_any(result)) {
        std::exception_ptr error;
        if (result.value.type() == typeid(std::exception_ptr)) {
            error = std::any_cast<std::exception_ptr>(result.value);
        }
        completed.push_back({result.request_id, error});
    }
}

void WorkerIOBackend::abort() {
    this->destroy_threads();
}

IOCompletion IOBackend::process_read_result(int slot_id, ssize_t result) {
    Chunk &chunk = this->context.chunks[slot_id];
    IOCompletion completion{slot_id, {}};
    try {
        if (result == -EAGAIN || result == -EINTR) {
            completion.retry = true;
            return completion;
        }
        std::string name = backend_to_string(this->context.backend);
        if (result < 0) {
            throw std::runtime_error(name + " read error for slot id: " +
                std::to_string(slot_id) + ", error: " + strerror(-result));
        }
        size_t aligned_retry_offset = ROUND_DOWN(chunk.bytes_completed, PAGE_SIZE);
        size_t covered = aligned_retry_offset + static_cast<size_t>(result);
        chunk.bytes_completed = std::min(chunk.logical_size,
            std::max(chunk.bytes_completed, covered));
        if (chunk.bytes_completed >= chunk.logical_size) {
            return completion;
        }
        if (result == 0) {
            throw std::runtime_error(name + " read made no progress before the tensor ended");
        }
        completion.retry = true;
    } catch (...) {
        completion.error = std::current_exception();
    }
    return completion;
}

} // namespace instanttensor
