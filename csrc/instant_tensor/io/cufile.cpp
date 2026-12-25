#include <instant_tensor/io/context.hpp>
#include <instant_tensor/dl_binding/cufile_binding.hpp>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <sys/stat.h>

namespace instanttensor {

using namespace cufile_binding;

namespace {

class CufileContext {
public:
    CufileContext() {
        auto t0 = std::chrono::high_resolution_clock::now();
        CUFILE_CHECK(cuFileDriverOpen());// This costs a long time (~2s)
        auto t1 = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> dt = t1 - t0;
        debug_log("cuFile Driver Opened in %.2f seconds", dt.count());
    }
    ~CufileContext() {
        CUFILE_CHECK(cuFileDriverClose());
        debug_log("cuFile Driver Closed");
    }
};

class CufileContextInitializer {
    unique_ptr<CufileContext> context;
    std::mutex mutex;
public:
    void initialize() {
        std::lock_guard<std::mutex> lock(this->mutex);
        if(!this->context) this->context = std::make_unique<CufileContext>();
    }
    void clear() {
        std::lock_guard<std::mutex> lock(this->mutex);
        this->context.reset();
    }
};

auto cufile_context_initializer = std::make_unique<CufileContextInitializer>();

} // namespace

void cleanup_cufile() {
    if (cufile_context_initializer) {
        cufile_context_initializer->clear();
    }
}

class CuFileBackend final : public WorkerIOBackend {
public:
    using WorkerIOBackend::WorkerIOBackend;
    vector<CUfileHandle_t> file_handles;
    void open_files() override;
    void close_files() override;
    void init_buffer() override;
    void destroy_buffer() override;
    IOSubmitStatus start_read_chunk(int slot_id) override;
    void init_worker() override {
        CUDA_CHECK(cudaSetDevice(this->context.device_idx));
    }
};

bool cufile_available(){// best-effort check
    return cufile_binding::init();
}

void CuFileBackend::open_files() {
    cufile_context_initializer->initialize();
    this->file_handles.resize(this->context.file_info.size());
    for (size_t i = 0; i < this->context.file_info.size(); ++i) {
        FileInfo &f = this->context.file_info[i];
        f.fd = ::open(f.filename.c_str(), O_RDONLY | O_DIRECT);
        if (f.fd < 0) {
            throw std::runtime_error("Failed to open file: " + f.filename);
        }
        struct stat st;
        if (fstat(f.fd, &st) < 0) { throw std::runtime_error("Failed to fstat file: " + f.filename); }
        f.size = st.st_size;
        CUfileDescr_t descr = {};
        descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
        descr.handle.fd = f.fd;
        CUFILE_CHECK(cuFileHandleRegister(&this->file_handles[i], &descr));
        // Cannot close fd here since cuFileHandleRegister requires fd to be different in value (int),
        // and closing here cause the OS to reuse fd value.
    }
}

void CuFileBackend::close_files() {
    for (size_t i = 0; i < this->file_handles.size(); ++i) {
        const FileInfo &f = this->context.file_info[i];
        if (this->file_handles[i]) cuFileHandleDeregister(this->file_handles[i]);
        ::close(f.fd);
    }
}

void CuFileBackend::init_buffer() {
    CUFILE_CHECK(cuFileBufRegister(this->context.aligned_device_staging_buffer, this->context.staging_size, 0));
}

void CuFileBackend::destroy_buffer() {
    CUFILE_CHECK(cuFileBufDeregister(this->context.aligned_device_staging_buffer));
}

IOSubmitStatus CuFileBackend::start_read_chunk(int slot_id) {
    const auto &chunk = this->context.chunks[slot_id];
    if (!chunk.logical_size) return IOSubmitStatus::Completed;
    auto handle = this->file_handles[chunk.file_index];
    size_t file_offset = chunk.file_offset;
    size_t device_offset = chunk.staging_buffer_offset;
    size_t logical_size = chunk.logical_size;
    this->submit_read(slot_id, [=, this]() {
        size_t completed = 0;
        while (completed < logical_size) {
            // cuFile supports unaligned ranges on O_DIRECT files, including retry tails.
            ssize_t result = cuFileRead(handle, this->context.aligned_device_staging_buffer, logical_size - completed,
                                       file_offset + completed, device_offset + completed);
            if (result < 0) {
                throw std::runtime_error("cuFileRead failed: " +
                    std::string(result == -1 ? std::strerror(errno) : CUFILE_ERRSTR(-result)));
            }
            if (!result || static_cast<size_t>(result) > logical_size - completed)
                throw std::runtime_error("Unexpected cuFile short read at EOF or invalid read length");
            completed += result;
        }
    });
    return IOSubmitStatus::Submitted;
}

std::unique_ptr<IOBackend> make_cufile_backend(IOContext &context) {
    return std::make_unique<CuFileBackend>(context);
}

} // namespace instanttensor
