#include <instant_tensor/io/context.hpp>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <libaio.h>
#include <sys/stat.h>

namespace instanttensor {

class AIOBackend final : public IOBackend {
public:
    using IOBackend::IOBackend;
    ~AIOBackend() override { this->destroy_threads(); }
    bool needs_host_buffer() const override { return true; }
    void open_files() override;
    void close_files() override;
    void destroy_context();
    void init_threads() override;
    void destroy_threads() override;
    void abort() override;
    IOSubmitStatus start_read_chunk(int slot_id) override { return this->schedule_read(slot_id); }
    void poll(std::vector<IOCompletion> &completed) override;
    IOSubmitStatus submit_read(int slot_id);
    IOSubmitStatus schedule_read(int slot_id);
    void drain_submissions();
    int next_io_worker_task_id();

    bool aio_context_initialized = false;
    io_context_t aio_ctx = {};
    vector<struct iocb> aio_iocbs;
    vector<struct iocb*> aio_iocb_ptrs;
    vector<struct io_event> aio_events;
    std::unordered_map<int, int> aio_last_page_submissions; // Helper request ID -> IO slot ID.
    int io_worker_task_id = 0;
    unique_ptr<SingleThreadTaskExecutor> last_page_reader_thread;
private:
    void open_file(FileInfo &file);
};

int AIOBackend::next_io_worker_task_id() {
    int request_id = this->io_worker_task_id;
    this->io_worker_task_id = static_cast<int>((static_cast<unsigned int>(request_id) + 1U) & 0x7fffffffU);
    return request_id;
}

void AIOBackend::init_threads() {
    this->last_page_reader_thread = std::make_unique<SingleThreadTaskExecutor>();
}

void AIOBackend::destroy_threads() {
    if (this->last_page_reader_thread) {
        this->drain_submissions();
        this->last_page_reader_thread->join();
    }
}

void AIOBackend::abort() {
    if (!this->aio_context_initialized) return;
    this->destroy_threads();
    this->destroy_context();
    this->aio_last_page_submissions.clear();
}

void AIOBackend::open_file(FileInfo &f) {
    int open_flags = O_RDONLY;
    if (this->context.backend == Backend::AIO) {// != AIO_BUFFERED
        open_flags |= O_DIRECT;
    }
    f.fd = ::open(f.filename.c_str(), open_flags);
    if (f.fd < 0) {
        throw std::runtime_error("Failed to open file: " + f.filename);
    }
    struct stat st;
    if (fstat(f.fd, &st) < 0) { throw std::runtime_error("Failed to fstat file: " + f.filename); }
    f.size = st.st_size;

    if (this->context.backend == Backend::AIO_BUFFERED) {
        posix_fadvise(f.fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    }
}

void AIOBackend::open_files() {
    int ret = io_setup(this->context.io_depth, &this->aio_ctx);
    if(ret < 0){
        print_and_throw(std::runtime_error("Failed to setup aio: " + std::string(strerror(-ret))));
    }
    this->aio_context_initialized = true;
    this->aio_iocbs.resize(this->context.io_depth);
    this->aio_iocb_ptrs.resize(this->context.io_depth);
    for(size_t i = 0; i < this->context.io_depth; i++) {
        this->aio_iocb_ptrs[i] = &this->aio_iocbs[i];
    }
    this->aio_events.resize(this->context.io_depth);
    for (auto &f : this->context.file_info) {
        this->open_file(f);
    }
}

void AIOBackend::close_files() {
    for (auto &f : this->context.file_info) {
        ::close(f.fd);
    }
    this->destroy_context();
}

void AIOBackend::destroy_context() {
    if (!this->aio_context_initialized) return;
    int ret = io_destroy(this->aio_ctx);
    if(ret < 0){
        print_and_throw(std::runtime_error("Failed to destroy aio: " + std::string(strerror(-ret))));
    }
    this->aio_context_initialized = false;
}

IOSubmitStatus AIOBackend::submit_read(int slot_id) {
    const auto &chunk = this->context.chunks[slot_id];
    size_t aligned_retry_offset = ROUND_DOWN(chunk.bytes_completed, PAGE_SIZE);
    struct iocb *iocb = this->aio_iocb_ptrs[slot_id];
    io_prep_pread(iocb, this->context.file_info[chunk.file_index].fd,
        (char*)this->context.host_staging_buffer_entry.ptr + chunk.staging_buffer_offset + aligned_retry_offset,
        chunk.aligned_size - aligned_retry_offset,
        chunk.file_offset + aligned_retry_offset);
    iocb->data = reinterpret_cast<void*>(static_cast<uintptr_t>(slot_id));
    int ret = io_submit(this->aio_ctx, 1, this->aio_iocb_ptrs.data() + slot_id);
    if (ret == -EAGAIN || ret == -EINTR || ret == 0) {
        return IOSubmitStatus::Retry;
    }
    if (ret != 1) {
        throw std::runtime_error("Failed to submit aio: " + std::string(strerror(-ret)));
    }
    return IOSubmitStatus::Submitted;
}

IOSubmitStatus AIOBackend::schedule_read(int slot_id) {
    const auto &chunk = this->context.chunks[slot_id];
    if (chunk.bytes_completed >= chunk.logical_size) {
        return IOSubmitStatus::Completed;
    } else if (chunk.logical_size != chunk.aligned_size) {
        int worker_request_id = this->next_io_worker_task_id();
        this->last_page_reader_thread->submit(worker_request_id,
            [this, slot_id]() { return this->submit_read(slot_id); });
        this->aio_last_page_submissions.emplace(worker_request_id, slot_id);
    } else {
        return this->submit_read(slot_id);
    }
    return IOSubmitStatus::Submitted;
}

void AIOBackend::poll(std::vector<IOCompletion> &completed) {
    SingleThreadTaskExecutor::ResultItem result;
    while (this->last_page_reader_thread->try_reap_any(result)) {
        int slot_id = this->aio_last_page_submissions.at(result.request_id);
        this->aio_last_page_submissions.erase(result.request_id);
        if (result.value.type() == typeid(std::exception_ptr)) {
            completed.push_back({slot_id, std::any_cast<std::exception_ptr>(result.value)});
        } else if (std::any_cast<IOSubmitStatus>(result.value) == IOSubmitStatus::Retry) {
            completed.push_back({slot_id, {}, true});
        }
    }
    timespec timeout{0, 0};
    int got = io_getevents(this->aio_ctx, 0, this->context.io_depth, this->aio_events.data(), &timeout);
    if (got == -EAGAIN || got == -EINTR) return;
    if (got < 0) {
        throw std::runtime_error("Failed to get aio events: " + std::string(strerror(-got)));
    }
    for (int i = 0; i < got; ++i) {
        const auto& event = this->aio_events[i];
        int slot_id = static_cast<int>(reinterpret_cast<uintptr_t>(event.data));
        // libaio declares res unsigned on some architectures; kernel errors are signed.
        ssize_t result = static_cast<ssize_t>(event.res);
        completed.push_back(this->process_read_result(slot_id, result));
    }
}

void AIOBackend::drain_submissions() {
    // IO completion can precede helper return. Consume late results before join
    // so the helper cannot be held up by its result queue during shutdown.
    SingleThreadTaskExecutor::ResultItem result;
    while (!this->aio_last_page_submissions.empty()) {
        if (this->last_page_reader_thread->try_reap_any(result)) {
            this->aio_last_page_submissions.erase(result.request_id);
        } else {
            std::this_thread::yield();
        }
    }
}

std::unique_ptr<IOBackend> make_aio_backend(IOContext &context) {
    return std::make_unique<AIOBackend>(context);
}

} // namespace instanttensor
