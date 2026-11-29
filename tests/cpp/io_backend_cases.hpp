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
        IOContext loader;
        loader.backend = kind;
        loader.device_idx = 7;
        loader.concurrency = 2;
        loader.io_backend = make_io_backend(kind, loader);
        worker_device_sets = 0;
        loader.io_backend->init_threads();
        loader.io_backend->destroy_threads();
        assert(worker_device_sets == ((kind == Backend::CUFILE || kind == Backend::FGDS) ? 2 : 0));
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
        bool worker = false;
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
                worker = true;
                break;
            case Backend::CUFILE:
                assert(dynamic_cast<CuFileBackend*>(backend.get()));
                assert(!backend->needs_host_buffer());
                worker = true;
                break;
            case Backend::FGDS:
                assert(dynamic_cast<FGDSBackend*>(backend.get()));
                assert(!backend->needs_host_buffer());
                worker = true;
                break;
        }
        loader.concurrency = 0;
        bool rejected = false;
        try { backend->validate_config(); }
        catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected == worker);
        loader.concurrency = 2;
        backend->validate_config();
    }
    bool rejected = false;
    try { make_io_backend(static_cast<Backend>(7), loader); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
}

void check_fgds_backend() {
    IOContext context;
    context.device_idx = 7; context.concurrency = 1; context.buffer_size = 16384;
    void *memory = aligned_alloc(PAGE_SIZE, context.buffer_size);
    context.device_buffer = memory;
    fgds_binding::fgds_regmem_fn = [](int device, const void *ptr, size_t size, void **target) {
        assert(device == 7 && size == 16384);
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
        assert(offset == 4096 && size == 8192 && file_offset == 8192);
        memset((char*)ptr + offset, 42, 4097); return 4097;
    };
    auto backend = make_fgds_backend(context);
    context.file_info.push_back({"unused",123,20000});
    context.chunks.resize(1);
    auto &state = context.chunks[0].io_state;
    state.rank_size = 4097; state.rank_file_offset = 8192; state.window_offset = 4096;
    state.io_request_id = 0;
    backend->init_buffer(); backend->init_threads();
    assert(backend->start_read_chunk(0) == IOSubmitStatus::Submitted);
    std::vector<IOCompletion> completed;
    while (completed.empty()) backend->poll(completed);
    assert(!completed[0].error);
    for (size_t i = 4096; i < 8193; ++i) assert(((char*)memory)[i] == 42);
    backend->destroy_threads(); backend->destroy_buffer();
    free(memory);
}
}
