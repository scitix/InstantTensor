#include <instant_tensor/io/context.hpp>
#include <instant_tensor/dl_binding/fgds_binding.hpp>
#include <fcntl.h>
#include <sys/stat.h>

namespace instanttensor {

using namespace fgds_binding;

class FGDSBackend final : public WorkerIOBackend {
public:
    using WorkerIOBackend::WorkerIOBackend;
    void open_files() override;
    void close_files() override;
    void init_buffer() override;
    void destroy_buffer() override;
    IOSubmitStatus start_read_chunk(chunk_id_t id) override;
    void init_worker() override {
        CUDA_CHECK(cudaSetDevice(this->context.device_idx));
    }

    bool context_initialized = false;
    void *device_staging_buffer = nullptr;
    size_t device_staging_buffer_size = 0;
    void *fgds_target_addr = nullptr;
};

// ─── availability check ────────────────────────────────────────────────────

bool fgds_available() {
    return fgds_binding::init();
}

// ─── file open / close ─────────────────────────────────────────────────────

void FGDSBackend::open_files() {
    if (fgds_open(this->context.device_idx) < 0) {
        throw std::runtime_error(
            "Failed to open fgds device for device " +
            std::to_string(this->context.device_idx) +
            ". Ensure the fgds kernel module is loaded and /dev/fgds" +
            std::to_string(this->context.device_idx) + " exists.");
    }
    this->context_initialized = true;
    for (auto &f : this->context.file_info) {
        // fgds uses O_DIRECT so the kernel driver can DMA directly from storage.
        f.fd = ::open(f.filename.c_str(), O_RDONLY | O_DIRECT);
        if (f.fd < 0) {
            throw std::runtime_error("Failed to open file: " + f.filename);
        }
        struct stat st;
        if (fstat(f.fd, &st) < 0) {
            throw std::runtime_error("Failed to fstat file: " + f.filename);
        }
        f.size = st.st_size;
        debug_log("fgds open file %d done\n", f.fd);
    }
}

void FGDSBackend::close_files() {
    for (auto &f : this->context.file_info) {
        ::close(f.fd);
    }
    if (this->context_initialized) {
        fgds_close(this->context.device_idx);
        this->context_initialized = false;
    }
}

// FGDS DMA lands in the common page-aligned device staging pool. The
// pipeline performs D2D only after the tensor's entire storage IO has completed.
void FGDSBackend::init_buffer() {
    this->device_staging_buffer = this->context.aligned_device_staging_buffer;
    this->device_staging_buffer_size = this->context.staging_size;
    int result = fgds_regmem(this->context.device_idx, this->device_staging_buffer,
                            this->device_staging_buffer_size, &this->fgds_target_addr);
    if (result < 0) throw std::runtime_error("fgds_regmem failed: " + std::to_string(result));
}

void FGDSBackend::destroy_buffer() {
    if (this->fgds_target_addr) {
        fgds_deregmem(this->context.device_idx, this->device_staging_buffer,
                     this->device_staging_buffer_size);
        this->fgds_target_addr = nullptr;
    }
}

IOSubmitStatus FGDSBackend::start_read_chunk(chunk_id_t id) {
    const auto &chunk = this->context.chunks[id];
    const auto &state = chunk.io_state;
    if (!state.rank_size) return IOSubmitStatus::Completed;
    size_t size = state.rank_size, offset = state.window_offset, file_offset = state.rank_file_offset;
    fgds_fileid_t file;
    file.fd = this->context.file_info[chunk.file_index].fd;
    file.deviceID = this->context.device_idx;
    this->worker_threads->submit(state.io_request_id, [=, this]() {
        size_t completed = 0;
        while (completed < size) {
            size_t aligned_retry_offset = ROUND_DOWN(completed, this->context.io_alignment);
            ssize_t result = fgds_read(file, this->device_staging_buffer, offset + aligned_retry_offset,
                ROUND_UP(size - aligned_retry_offset, this->context.io_alignment), file_offset + aligned_retry_offset);
            if (result < 0) throw std::runtime_error("fgds_read failed: " + std::string(FGDS_ERRSTR((int)result)));
            if (result == 0)
                throw std::runtime_error("Unexpected fgds short read before tensor end");
            completed = std::max(completed, aligned_retry_offset + static_cast<size_t>(result));
        }
    });
    return IOSubmitStatus::Submitted;
}

std::unique_ptr<IOBackend> make_fgds_backend(IOContext &context) {
    return std::make_unique<FGDSBackend>(context);
}

} // namespace instanttensor
