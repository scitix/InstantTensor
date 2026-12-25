#pragma once

// Included after the concrete implementations in test_io_polling.cpp.
// All device operations below use the existing dynamic-library bindings.
namespace {
std::atomic<int> worker_device_sets{0};

void check_worker_device_setup() {
    auto saved_device = cuda_binding::cudaSetDevice_fn;
    cuda_binding::cudaSetDevice_fn = [](int device) {
        assert(device == 7);
        ++worker_device_sets;
        return cudaSuccess;
    };
    for (Backend kind : {Backend::AIO, Backend::MMAP, Backend::CUFILE, Backend::FGDS, Backend::HDFS}) {
        for (size_t io_depth : {size_t(1), size_t(3)}) {
            IOContext loader;
            loader.backend = kind;
            loader.device_idx = 7;
            loader.io_depth = io_depth;
            loader.io_backend = make_io_backend(kind, loader);
            worker_device_sets = 0;
            loader.io_backend->init_threads();
            if (kind != Backend::AIO) {
                // All io_depth synchronous operations must be able to run together,
                // not wait behind a smaller, independently sized worker pool.
                auto &backend = static_cast<WorkerIOBackend&>(*loader.io_backend);
                std::atomic<size_t> entered{0};
                std::atomic<bool> release{false};
                for (size_t slot = 0; slot < io_depth; ++slot) {
                    backend.worker_threads->submit(static_cast<int>(slot), [&]() {
                        ++entered;
                        while (!release.load()) std::this_thread::yield();
                    });
                }
                auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (entered < io_depth && std::chrono::steady_clock::now() < deadline)
                    std::this_thread::yield();
                bool all_running = entered == io_depth;
                release = true;
                loader.io_backend->destroy_threads();
                assert(all_running);
                std::vector<IOCompletion> completed;
                backend.poll(completed);
                assert(completed.size() == io_depth);
                for (const auto &completion : completed) assert(!completion.error);
            }
            loader.io_backend->destroy_threads();
            assert(worker_device_sets == ((kind == Backend::CUFILE || kind == Backend::FGDS) ? io_depth : 0));
        }
    }
    cuda_binding::cudaSetDevice_fn = saved_device;
}

void check_backend_factory() {
    IOContext loader;
    for (Backend kind : {Backend::AIO, Backend::AIO_BUFFERED, Backend::URING,
                         Backend::URING_BUFFERED, Backend::MMAP, Backend::CUFILE,
                         Backend::FGDS, Backend::HDFS}) {
        loader.backend = kind;
        auto backend = make_io_backend(kind, loader);
        switch (kind) {
            case Backend::AIO:
            case Backend::AIO_BUFFERED:
                assert(dynamic_cast<AIOBackend*>(backend.get()));
                assert(backend->needs_host_buffer());
                break;
            case Backend::URING:
            case Backend::URING_BUFFERED:
                assert(dynamic_cast<UringBackend*>(backend.get()));
                assert(backend->needs_host_buffer());
                break;
            case Backend::MMAP:
                assert(dynamic_cast<MmapBackend*>(backend.get()));
                assert(backend->needs_host_buffer());
                break;
            case Backend::CUFILE:
                assert(dynamic_cast<CuFileBackend*>(backend.get()));
                assert(!backend->needs_host_buffer());
                break;
            case Backend::FGDS:
                assert(dynamic_cast<FGDSBackend*>(backend.get()));
                assert(!backend->needs_host_buffer());
                break;
            case Backend::HDFS:
                assert(dynamic_cast<HDFSBackend*>(backend.get()));
                assert(backend->needs_host_buffer());
                break;
        }
    }
    bool rejected = false;
    try { make_io_backend(static_cast<Backend>(Backend::HDFS + 1), loader); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
}

void check_hdfs_backend() {
    struct SymbolResetGuard {
        ~SymbolResetGuard() {
            cleanup_hdfs();
            hdfs_binding::reset_symbols();
        }
    } reset_guard;

    static std::string captured_nn;
    static std::string captured_user;
    static std::string captured_path;
    static bool captured_force_new = false;
    static int pread_calls = 0;
    static int disconnect_calls = 0;
    captured_nn.clear();
    captured_user.clear();
    captured_path.clear();
    captured_force_new = false;
    pread_calls = 0;
    disconnect_calls = 0;

    hdfs_binding::hdfsNewBuilder_fn = []() -> hdfs_binding::hdfsBuilder* {
        captured_force_new = false;
        return reinterpret_cast<hdfs_binding::hdfsBuilder*>(0x10);
    };
    hdfs_binding::hdfsBuilderSetForceNewInstance_fn = [](hdfs_binding::hdfsBuilder *bld) {
        assert(bld == reinterpret_cast<hdfs_binding::hdfsBuilder*>(0x10));
        captured_force_new = true;
    };
    hdfs_binding::hdfsBuilderSetNameNode_fn = [](hdfs_binding::hdfsBuilder *bld, const char *nn) {
        assert(bld == reinterpret_cast<hdfs_binding::hdfsBuilder*>(0x10));
        captured_nn = nn;
    };
    hdfs_binding::hdfsBuilderSetUserName_fn = [](hdfs_binding::hdfsBuilder *bld, const char *user) {
        assert(bld == reinterpret_cast<hdfs_binding::hdfsBuilder*>(0x10));
        captured_user = user;
    };
    hdfs_binding::hdfsBuilderConnect_fn = [](hdfs_binding::hdfsBuilder*) -> hdfs_binding::hdfsFS {
        return reinterpret_cast<hdfs_binding::hdfsFS>(0x20);
    };
    hdfs_binding::hdfsDisconnect_fn = [](hdfs_binding::hdfsFS fs) -> int {
        assert(fs == reinterpret_cast<hdfs_binding::hdfsFS>(0x20));
        ++disconnect_calls;
        return 0;
    };
    hdfs_binding::hdfsGetPathInfo_fn = [](hdfs_binding::hdfsFS fs, const char *path) -> hdfs_binding::hdfsFileInfo* {
        assert(fs == reinterpret_cast<hdfs_binding::hdfsFS>(0x20));
        captured_path = path;
        auto *info = new hdfs_binding::hdfsFileInfo{};
        info->mKind = hdfs_binding::kObjectKindFile;
        info->mSize = static_cast<hdfs_binding::tOffset>(3 * PAGE_SIZE + 17);
        return info;
    };
    hdfs_binding::hdfsFreeFileInfo_fn = [](hdfs_binding::hdfsFileInfo *info, int count) {
        assert(count == 1);
        delete info;
    };
    hdfs_binding::hdfsOpenFile_fn = [](hdfs_binding::hdfsFS fs, const char *path, int flags,
                                       int, short, hdfs_binding::tSize) -> hdfs_binding::hdfsFile {
        assert(fs == reinterpret_cast<hdfs_binding::hdfsFS>(0x20));
        assert(std::string(path) == "/models/weights.safetensors");
        assert(flags == O_RDONLY);
        return reinterpret_cast<hdfs_binding::hdfsFile>(0x30);
    };
    hdfs_binding::hdfsCloseFile_fn = [](hdfs_binding::hdfsFS fs, hdfs_binding::hdfsFile file) -> int {
        assert(fs == reinterpret_cast<hdfs_binding::hdfsFS>(0x20));
        assert(file == reinterpret_cast<hdfs_binding::hdfsFile>(0x30));
        return 0;
    };
    hdfs_binding::hdfsPread_fn = [](hdfs_binding::hdfsFS fs, hdfs_binding::hdfsFile file,
                                    hdfs_binding::tOffset pos, void *buf,
                                    hdfs_binding::tSize len) -> hdfs_binding::tSize {
        assert(fs == reinterpret_cast<hdfs_binding::hdfsFS>(0x20));
        assert(file == reinterpret_cast<hdfs_binding::hdfsFile>(0x30));
        ++pread_calls;
        if (pread_calls == 1) {
            errno = EINTR;
            return -1;
        }
        if (pread_calls == 2) {
            assert(pos == static_cast<hdfs_binding::tOffset>(2 * PAGE_SIZE));
            assert(len == static_cast<hdfs_binding::tSize>(PAGE_SIZE + 17));
            std::memset(buf, 0x5A, PAGE_SIZE);
            return static_cast<hdfs_binding::tSize>(PAGE_SIZE);
        }
        assert(pos == static_cast<hdfs_binding::tOffset>(3 * PAGE_SIZE));
        assert(len == 17);
        std::memset(buf, 0x5A, 17);
        return 17;
    };

    IOContext context;
    context.backend = Backend::HDFS;
    context.io_depth = 2;
    context.staging_size = 4 * PAGE_SIZE;
    std::vector<char> memory(context.staging_size, 0);
    context.host_staging_buffer_entry = {memory.data(), memory.size()};
    context.file_info.push_back({"hdfs://alice@nn-ha:8020/models/weights.safetensors", -1, 0});
    context.chunks.resize(1);
    auto &chunk = context.chunks[0];
    chunk.aligned_size = 2 * PAGE_SIZE;
    chunk.logical_size = PAGE_SIZE + 17;
    chunk.file_offset = 2 * PAGE_SIZE;
    chunk.staging_buffer_offset = PAGE_SIZE;

    auto backend = make_hdfs_backend(context);
    backend->open_files();
    assert(captured_force_new);
    assert(captured_nn == "hdfs://nn-ha:8020");
    assert(captured_user == "alice");
    assert(captured_path == "/models/weights.safetensors");
    assert(context.file_info[0].size == static_cast<off_t>(3 * PAGE_SIZE + 17));

    backend->init_threads();
    // Clearing the global connection cache while a backend is open must keep the underlying
    // hdfsFS alive until in-flight reads complete and close_files() releases the last handle.
    cleanup_hdfs();
    assert(disconnect_calls == 0);
    assert(backend->start_read_chunk(0) == IOSubmitStatus::Submitted);
    std::vector<IOCompletion> completed;
    while (completed.empty()) backend->poll(completed);
    assert(completed.size() == 1 && !completed[0].error);
    assert(pread_calls == 3);
    for (size_t i = PAGE_SIZE; i < 2 * PAGE_SIZE + 17; ++i) {
        assert(memory[i] == 0x5A);
    }
    backend->destroy_threads();
    assert(disconnect_calls == 0);
    backend->close_files();
    assert(disconnect_calls == 1);
    cleanup_hdfs();

    // Multi-shard parallel open_files() closes already-opened handles if any shard fails
    // and surfaces Java exception root causes when libhdfs provides them.
    static std::atomic<int> open_count{0};
    static std::atomic<int> close_count{0};
    open_count.store(0);
    close_count.store(0);
    hdfs_binding::hdfsGetLastExceptionRootCause_fn = []() -> char* {
        return const_cast<char*>("java.io.FileNotFoundException: /models/missing.safetensors");
    };
    hdfs_binding::hdfsGetPathInfo_fn = [](hdfs_binding::hdfsFS, const char *path) -> hdfs_binding::hdfsFileInfo* {
        if (std::string(path) == "/models/missing.safetensors") {
            errno = ENOENT;
            return nullptr;
        }
        auto *info = new hdfs_binding::hdfsFileInfo{};
        info->mKind = hdfs_binding::kObjectKindFile;
        info->mSize = static_cast<hdfs_binding::tOffset>(PAGE_SIZE);
        return info;
    };
    hdfs_binding::hdfsOpenFile_fn = [](hdfs_binding::hdfsFS, const char*, int,
                                       int, short, hdfs_binding::tSize) -> hdfs_binding::hdfsFile {
        open_count.fetch_add(1, std::memory_order_relaxed);
        return reinterpret_cast<hdfs_binding::hdfsFile>(0x30);
    };
    hdfs_binding::hdfsCloseFile_fn = [](hdfs_binding::hdfsFS, hdfs_binding::hdfsFile) -> int {
        close_count.fetch_add(1, std::memory_order_relaxed);
        return 0;
    };

    IOContext multi_ctx;
    multi_ctx.backend = Backend::HDFS;
    multi_ctx.file_info.push_back({"hdfs://nn-ha:8020/models/s0.safetensors", -1, 0});
    multi_ctx.file_info.push_back({"hdfs://nn-ha:8020/models/s1.safetensors", -1, 0});
    auto multi_ok = make_hdfs_backend(multi_ctx);
    multi_ok->open_files();
    assert(open_count.load() == 2);
    multi_ok->close_files();
    assert(close_count.load() == 2);

    open_count.store(0);
    close_count.store(0);
    multi_ctx.file_info.push_back({"hdfs://nn-ha:8020/models/missing.safetensors", -1, 0});
    auto multi_fail = make_hdfs_backend(multi_ctx);
    std::string fail_msg;
    try {
        multi_fail->open_files();
    } catch (const std::runtime_error &e) {
        fail_msg = e.what();
    }
    assert(!fail_msg.empty());
    assert(fail_msg.find("FileNotFoundException") != std::string::npos);
    assert(close_count.load() == open_count.load());
    cleanup_hdfs();

    // libhdfs EINTERNAL (errno == 255) surfaces an actionable CLASSPATH/JNI hint.
    hdfs_binding::hdfsGetLastExceptionRootCause_fn = []() -> char* { return nullptr; };
    hdfs_binding::hdfsBuilderConnect_fn = [](hdfs_binding::hdfsBuilder*) -> hdfs_binding::hdfsFS {
        errno = 255;
        return nullptr;
    };
    IOContext jni_err_ctx;
    jni_err_ctx.backend = Backend::HDFS;
    jni_err_ctx.file_info.push_back({"hdfs://nn-ha:8020/models/s0.safetensors", -1, 0});
    auto jni_err_backend = make_hdfs_backend(jni_err_ctx);
    std::string jni_err_msg;
    try {
        jni_err_backend->open_files();
    } catch (const std::runtime_error &e) {
        jni_err_msg = e.what();
    }
    assert(jni_err_msg.find("errno 255") != std::string::npos);
    assert(jni_err_msg.find("CLASSPATH") != std::string::npos);
    cleanup_hdfs();
}

void check_fgds_backend() {
    IOContext context;
    context.device_idx = 7; context.io_depth = 1; context.staging_size = 4 * PAGE_SIZE;
    void *memory = aligned_alloc(PAGE_SIZE, context.staging_size);
    context.aligned_device_staging_buffer = memory;
    fgds_binding::fgds_regmem_fn = [](int device, const void *ptr, size_t size, void **target) {
        assert(device == 7 && size == 4 * PAGE_SIZE);
        *target = const_cast<void*>(ptr); return 0;
    };
    fgds_binding::fgds_deregmem_fn = [](int, const void*, size_t) { return 0; };
    cuda_binding::cudaSetDevice_fn = [](int) { return cudaSuccess; };
    cuda_binding::cudaMemcpyAsync_fn = [](void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) {
        assert(false && "backend must not perform D2D before whole-tensor completion"); return cudaSuccess;
    };
    fgds_binding::fgds_read_fn = [](fgds_binding::fgds_fileid_t file, void *ptr,
                                  off_t offset, ssize_t size, off_t file_offset) -> ssize_t {
        assert(file.fd == 123 && file.deviceID == 7);
        // A short first read leaves one byte in the last page.
        const bool first = offset == PAGE_SIZE;
        assert(offset == (first ? PAGE_SIZE : 2 * PAGE_SIZE));
        assert(file_offset == offset + PAGE_SIZE);
        assert(size == (first ? 2 * PAGE_SIZE : PAGE_SIZE));
        size_t bytes = first ? PAGE_SIZE : 1;
        memset((char*)ptr + offset, 42, bytes);
        return bytes;
    };
    auto backend = make_fgds_backend(context);
    context.file_info.push_back({"unused", 123, static_cast<off_t>(3 * PAGE_SIZE + 1)});
    context.chunks.resize(1);
    auto &chunk = context.chunks[0];
    chunk.aligned_size = 2 * PAGE_SIZE;
    chunk.logical_size = PAGE_SIZE + 1;
    chunk.file_offset = 2 * PAGE_SIZE;
    chunk.staging_buffer_offset = PAGE_SIZE;
    backend->init_buffer(); backend->init_threads();
    assert(backend->start_read_chunk(0) == IOSubmitStatus::Submitted);
    std::vector<IOCompletion> completed;
    while (completed.empty()) backend->poll(completed);
    assert(!completed[0].error);
    for (size_t i = PAGE_SIZE; i < 2 * PAGE_SIZE + 1; ++i) assert(((char*)memory)[i] == 42);
    backend->destroy_threads(); backend->destroy_buffer();
    free(memory);
}
}
