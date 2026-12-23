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
    for (Backend kind : {Backend::AIO, Backend::MMAP, Backend::CUFILE, Backend::FGDS}) {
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
                         Backend::FGDS}) {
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
        }
    }
    bool rejected = false;
    try { make_io_backend(static_cast<Backend>(7), loader); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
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
