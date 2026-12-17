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
    vector<OVERLAPPED_ENTRY> events;
    size_t pending = 0;

    IOCompletion finish(Read &read) {
        const Chunk &chunk = loader.chunks[read.chunk_id];
        DWORD count;
        // A successful batch dequeue does not imply success for each individual read.
        if (!GetOverlappedResult(files[chunk.file_index], &read, &count, FALSE))
            throw std::system_error(GetLastError(), std::system_category(), "ReadFile");
        if (count <= chunk.io_state.bytes_completed % loader.rank_alignment)
            throw std::system_error(ERROR_HANDLE_EOF, std::system_category(), "ReadFile");
        return process_read_result(read.chunk_id, count);
    }

    IOSubmitStatus submit(chunk_id_t id) {
        const Chunk &chunk = loader.chunks[id];
        const ChunkIOState &state = chunk.io_state;
        auto &read = reads[id % loader.io_depth];
        read = {};
        read.chunk_id = id;
        size_t start = ROUND_DOWN(state.bytes_completed, loader.rank_alignment);
        size_t offset = state.rank_file_offset + start;
        read.Offset = static_cast<DWORD>(offset);
        read.OffsetHigh = static_cast<DWORD>(offset >> 32);
        char *dst = loader.is_cpu()
            ? static_cast<char*>(loader.device_buffer) + chunk.device_buffer_offset
            : static_cast<char*>(loader.host_buffer) + state.window_offset;
        DWORD size = static_cast<DWORD>(ROUND_UP(state.rank_size - start, loader.rank_alignment));
        if (ReadFile(files[chunk.file_index], dst + start, size, nullptr, &read)) {
            // FILE_SKIP_COMPLETION_PORT_ON_SUCCESS keeps cache hits off the port.
            auto result = finish(read);
            if (result.error) std::rethrow_exception(result.error);
            return result.retry ? IOSubmitStatus::Retry : IOSubmitStatus::Completed;
        }
        DWORD error = GetLastError();
        if (error != ERROR_IO_PENDING)
            throw std::system_error(error, std::system_category(), "ReadFile");
        ++pending;
        return IOSubmitStatus::Submitted;
    }

public:
    using IOBackend::IOBackend;

    bool needs_host_buffer() const override { return !loader.is_cpu(); }

    void open_files() override {
        reads.resize(loader.io_depth);
        events.resize(loader.io_depth);
        files.reserve(loader.file_info.size());
        port = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
        if (!port) throw std::system_error(GetLastError(), std::system_category(), "CreateIoCompletionPort");
        bool direct = loader.backend == Backend::IOCP;
        DWORD flags = FILE_FLAG_OVERLAPPED | (direct ? FILE_FLAG_NO_BUFFERING : FILE_FLAG_SEQUENTIAL_SCAN);
        for (auto &file : loader.file_info) {
            auto path = std::filesystem::u8path(file.filename);
            HANDLE handle = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                                        nullptr, OPEN_EXISTING, flags, nullptr);
            if (handle == INVALID_HANDLE_VALUE) {
                std::error_code error(GetLastError(), std::system_category());
                throw std::filesystem::filesystem_error("CreateFileW", path, error);
            }
            files.push_back(handle);
            LARGE_INTEGER length;
            if (!GetFileSizeEx(handle, &length))
                throw std::system_error(GetLastError(), std::system_category(), "GetFileSizeEx");
            file.size = length.QuadPart;
            if (direct) {
                FILE_STORAGE_INFO storage{};
                if (!GetFileInformationByHandleEx(handle, FileStorageInfo, &storage, sizeof(storage)))
                    throw std::system_error(GetLastError(), std::system_category(), "FileStorageInfo");
                // Use one alignment compatible with every shard and staging slot.
                size_t sector = max(storage.LogicalBytesPerSector, storage.PhysicalBytesPerSectorForAtomicity);
                if (!storage.LogicalBytesPerSector || sector % storage.LogicalBytesPerSector || (sector & (sector - 1)))
                    throw std::runtime_error("Unsupported sector size for unbuffered IOCP reads");
                loader.rank_alignment = max(loader.rank_alignment, sector);
            }
            if (!CreateIoCompletionPort(handle, port, 0, 0))
                throw std::system_error(GetLastError(), std::system_category(), "CreateIoCompletionPort");
            if (!SetFileCompletionNotificationModes(handle, FILE_SKIP_COMPLETION_PORT_ON_SUCCESS |
                                                           FILE_SKIP_SET_EVENT_ON_HANDLE))
                throw std::system_error(GetLastError(), std::system_category(), "SetFileCompletionNotificationModes");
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
        if (!pending) return;
        ULONG count;
        // A full queue cannot accept more work until a slot completes.
        DWORD timeout = pending == loader.io_depth ? INFINITE : 0;
        if (!GetQueuedCompletionStatusEx(port, events.data(), static_cast<ULONG>(pending), &count, timeout, FALSE)) {
            DWORD error = GetLastError();
            if (error == WAIT_TIMEOUT) return;
            throw std::system_error(error, std::system_category(), "GetQueuedCompletionStatusEx");
        }
        // On error abort() must drain only packets still on the port.
        pending -= count;
        completed.reserve(completed.size() + count);
        for (ULONG i = 0; i < count; ++i) {
            completed.push_back(finish(*static_cast<Read*>(events[i].lpOverlapped)));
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
