#pragma once

#include <instant_tensor/types.hpp>

namespace instanttensor {

struct IOContext;

// IOContext owns the common staging pool and reusable request slots.
// Each backend owns its native context, registrations and helper workers.
class IOBackend {
public:
    explicit IOBackend(IOContext &context) : context(context) {}
    virtual ~IOBackend() = default;

    virtual bool needs_host_buffer() const { return false; }
    virtual void open_files() = 0;
    virtual void close_files() = 0;
    // Backend allocations/registrations, after files and common buffers are ready;
    // release registrations before freeing the common buffers.
    virtual void init_buffer() {}
    virtual void destroy_buffer() {}
    virtual void init_threads() {}
    virtual void destroy_threads() {}

    // Submission, polling and abort all run on the IO thread.
    // abort must finish accepted IO before publishing errors and releasing buffers.
    virtual IOSubmitStatus start_read_chunk(int slot_id) = 0;
    virtual void poll(std::vector<IOCompletion> &completed) = 0;
    virtual void abort() = 0;

protected:
    // Advance read progress and report logical completion, retry, or error.
    IOCompletion process_read_result(int slot_id, ssize_t result);
    IOContext &context;
};

// Synchronous APIs run in workers and share completion collection and draining.
class WorkerIOBackend : public IOBackend {
public:
    using IOBackend::IOBackend;
    std::unique_ptr<ThreadPoolTaskExecutor> worker_threads;

    void init_threads() override;
    void destroy_threads() override;
    void poll(std::vector<IOCompletion> &completed) override;
    void abort() override;

protected:
    template<class F>
    void submit_read(int slot_id, F read);

    // CPU-only workers need no CUDA context; device backends override this.
    virtual void init_worker() {}
};

std::unique_ptr<IOBackend> make_io_backend(Backend backend, IOContext &context);
std::unique_ptr<IOBackend> make_aio_backend(IOContext &context);
std::unique_ptr<IOBackend> make_uring_backend(IOContext &context);
std::unique_ptr<IOBackend> make_mmap_backend(IOContext &context);
std::unique_ptr<IOBackend> make_cufile_backend(IOContext &context);
std::unique_ptr<IOBackend> make_fgds_backend(IOContext &context);
std::unique_ptr<IOBackend> make_hdfs_backend(IOContext &context);

// Release process-wide backend resources at module shutdown.
void cleanup_io_backends();
void cleanup_hdfs();

BackendStatus uring_status();
BackendStatus hdfs_status();
bool cufile_available();
bool fgds_available();
bool hdfs_available();
std::pair<int64_t, string> hdfs_read_header_bytes(const string &filename);

} // namespace instanttensor
