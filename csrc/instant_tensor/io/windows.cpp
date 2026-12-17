#include <instant_tensor/loader.hpp>
#include <filesystem>
#include <system_error>

namespace instanttensor {

class IOCPBackend final : public IOBackend {
    struct Read : OVERLAPPED {
        chunk_id_t chunk_id;
    };

    HANDLE port = nullptr;
    vector<HANDLE> files;
    vector<Read> reads;
    size_t pending = 0;

    IOSubmitStatus submit(chunk_id_t id) {
        const Chunk &chunk = loader.chunks[id];
        const ChunkIOState &state = chunk.io_state;
        auto &read = reads[id % loader.io_depth];
        read = {};
        read.chunk_id = id;
        size_t offset = state.rank_file_offset + state.bytes_completed;
        read.Offset = static_cast<DWORD>(offset);
        read.OffsetHigh = static_cast<DWORD>(offset >> 32);
        char *dst = loader.is_cpu()
            ? static_cast<char*>(loader.device_buffer) + chunk.device_buffer_offset
            : static_cast<char*>(loader.host_buffer) + state.window_offset;
        DWORD size = static_cast<DWORD>(state.rank_size - state.bytes_completed);
        if (!ReadFile(files[chunk.file_index], dst + state.bytes_completed, size, nullptr, &read)) {
            DWORD error = GetLastError();
            if (error != ERROR_IO_PENDING)
                throw std::system_error(error, std::system_category(), "ReadFile");
        }
        // Even immediate successes enqueue a packet on the completion port.
        ++pending;
        return IOSubmitStatus::Submitted;
    }

public:
    using IOBackend::IOBackend;

    bool needs_host_buffer() const override { return !loader.is_cpu(); }

    void open_files() override {
        reads.resize(loader.io_depth);
        files.reserve(loader.file_info.size());
        port = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
        if (!port) throw std::system_error(GetLastError(), std::system_category(), "CreateIoCompletionPort");
        for (auto &file : loader.file_info) {
            auto path = std::filesystem::u8path(file.filename);
            HANDLE handle = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                                        nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
            if (handle == INVALID_HANDLE_VALUE) {
                std::error_code error(GetLastError(), std::system_category());
                throw std::filesystem::filesystem_error("CreateFileW", path, error);
            }
            files.push_back(handle);
            LARGE_INTEGER length;
            if (!GetFileSizeEx(handle, &length))
                throw std::system_error(GetLastError(), std::system_category(), "GetFileSizeEx");
            file.size = length.QuadPart;
            if (!CreateIoCompletionPort(handle, port, 0, 0))
                throw std::system_error(GetLastError(), std::system_category(), "CreateIoCompletionPort");
        }
    }

    void close_files() override {
        for (HANDLE file : files) CloseHandle(file);
        files.clear();
        if (port) CloseHandle(port);
        port = nullptr;
    }

    IORequest post_read_chunk(const ChunkIOParams &p) override {
        auto &state = loader.chunks[p.chunk_id].io_state;
        state.io_request_id = loader.next_loader_task_id();
        loader.io_thread->submit(state.io_request_id, [this, id = p.chunk_id] { return submit(id); });
        return {loader.io_thread.get(), state.io_request_id, loader.is_cpu()};
    }

    void poll(vector<IOCompletion> &completed) override {
        while (pending) {
            DWORD count;
            ULONG_PTR key;
            OVERLAPPED *io;
            BOOL ok = GetQueuedCompletionStatus(port, &count, &key, &io, 0);
            if (io) --pending;
            if (!ok) {
                DWORD error = GetLastError();
                if (!io && error == WAIT_TIMEOUT) return;
                throw std::system_error(error, std::system_category(), "GetQueuedCompletionStatus");
            }
            if (!count) throw std::system_error(ERROR_HANDLE_EOF, std::system_category(), "ReadFile");
            completed.push_back(process_read_result(static_cast<Read*>(io)->chunk_id, count));
        }
    }

    void abort() override {
        if (!pending) return;
        for (HANDLE file : files) CancelIoEx(file, nullptr);
        // CancelIoEx is asynchronous; drain packets before releasing any ring slots.
        while (pending) {
            DWORD count;
            ULONG_PTR key;
            OVERLAPPED *io;
            GetQueuedCompletionStatus(port, &count, &key, &io, INFINITE);
            if (io) --pending;
        }
    }
};

std::unique_ptr<IOBackend> make_iocp_backend(Loader &loader) {
    return std::make_unique<IOCPBackend>(loader);
}

} // namespace instanttensor
