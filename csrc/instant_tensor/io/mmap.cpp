#include <instant_tensor/io/context.hpp>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <sys/mman.h>
#include <sys/stat.h>

namespace instanttensor {
namespace {

class Munmaper {
    std::mutex mutex;
    vector<pair<void*, size_t>> mapped_memory;
public:
    ~Munmaper() noexcept(false) {
        this->clear();
    }
    void clear() {
        vector<pair<void*, size_t>> to_unmap;
        {
            std::lock_guard<std::mutex> lock(this->mutex);
            to_unmap.swap(this->mapped_memory);
        }
        for (auto& ptr : to_unmap) {
            int ret = munmap(ptr.first, ptr.second);
            if (ret != 0) {
                throw std::runtime_error("Failed to munmap: " + std::string(strerror(errno)));
            }
        }
    }
    void add(void* ptr, size_t size) {
        std::lock_guard<std::mutex> lock(this->mutex);
        this->mapped_memory.emplace_back(std::make_pair(ptr, size));
    }
};

auto munmaper = std::make_unique<Munmaper>();

} // namespace

void cleanup_mmap() {
    if (munmaper) {
        munmaper->clear();
    }
}

class MmapBackend final : public WorkerIOBackend {
public:
    using WorkerIOBackend::WorkerIOBackend;
    vector<void*> file_mappings;
    bool needs_host_buffer() const override { return true; }
    void open_files() override;
    void close_files() override;
    IOSubmitStatus start_read_chunk(int slot_id) override;
};

void MmapBackend::open_files() {
    this->file_mappings.resize(this->context.file_info.size());
    for (size_t i = 0; i < this->context.file_info.size(); ++i) {
        FileInfo &f = this->context.file_info[i];
        f.fd = ::open(f.filename.c_str(), O_RDONLY);
        if (f.fd < 0) {
            throw std::runtime_error("Failed to open file: " + f.filename);
        }
        struct stat st;
        if (fstat(f.fd, &st) < 0) { throw std::runtime_error("Failed to fstat file: " + f.filename); }
        f.size = st.st_size;

        this->file_mappings[i] = mmap(NULL, f.size, PROT_READ, MAP_SHARED, f.fd, 0);
        if (this->file_mappings[i] == MAP_FAILED) {
            throw std::runtime_error("Failed to mmap file: " + f.filename);
        }
    }
}

void MmapBackend::close_files() {
    for (size_t i = 0; i < this->file_mappings.size(); ++i) {
        const FileInfo &f = this->context.file_info[i];
        // NOTE: Since munmap is very slow, we defer it to exit time
        if (this->file_mappings[i] && this->file_mappings[i] != MAP_FAILED)
            munmaper->add(this->file_mappings[i], f.size);
        ::close(f.fd);
    }
}

IOSubmitStatus MmapBackend::start_read_chunk(int slot_id) {
    const auto &chunk = this->context.chunks[slot_id];
    if (!chunk.logical_size) return IOSubmitStatus::Completed;
    void *source = (char*)this->file_mappings[chunk.file_index] + chunk.file_offset;
    void *destination = (char*)this->context.host_staging_buffer_entry.ptr + chunk.staging_buffer_offset;
    this->submit_read(slot_id,
        [source, destination, logical_size = chunk.logical_size]() { memcpy(destination, source, logical_size); });
    return IOSubmitStatus::Submitted;
}

std::unique_ptr<IOBackend> make_mmap_backend(IOContext &context) {
    return std::make_unique<MmapBackend>(context);
}

} // namespace instanttensor
