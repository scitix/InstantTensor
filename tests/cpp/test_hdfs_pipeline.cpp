#include <instant_tensor/loader.hpp>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace instanttensor {
void cleanup_cufile() {}
void cleanup_mmap() {}
std::unique_ptr<IOBackend> make_aio_backend(IOContext &) { return nullptr; }
std::unique_ptr<IOBackend> make_uring_backend(IOContext &) { return nullptr; }
std::unique_ptr<IOBackend> make_mmap_backend(IOContext &) { return nullptr; }
std::unique_ptr<IOBackend> make_cufile_backend(IOContext &) { return nullptr; }
std::unique_ptr<IOBackend> make_fgds_backend(IOContext &) { return nullptr; }
} // namespace instanttensor

#include "../../csrc/instant_tensor/loader.cpp"
#include "../../csrc/instant_tensor/io/backend.cpp"
#include "../../csrc/instant_tensor/io/hdfs.cpp"

using namespace instanttensor;

static void stub_cuda_on_cpu() {
    cuda_binding::lib_handle = reinterpret_cast<void*>(2);
    cudaSetDevice_fn = [](int) { return cudaSuccess; };
    cudaMalloc_fn = [](void **ptr, size_t size) { *ptr = std::malloc(size); return cudaSuccess; };
    cudaFree_fn = [](void *ptr) { std::free(ptr); return cudaSuccess; };
    cudaHostRegister_fn = [](void*, size_t, unsigned) { return cudaSuccess; };
    cudaHostUnregister_fn = [](void*) { return cudaSuccess; };
    cudaStreamCreateWithFlags_fn = [](cudaStream_t *stream, unsigned) {
        *stream = reinterpret_cast<void*>(2);
        return cudaSuccess;
    };
    cudaStreamDestroy_fn = [](cudaStream_t) { return cudaSuccess; };
    cudaEventCreateWithFlags_fn = [](cudaEvent_t *event, unsigned) {
        *event = reinterpret_cast<void*>(2);
        return cudaSuccess;
    };
    cudaEventRecord_fn = [](cudaEvent_t, cudaStream_t) { return cudaSuccess; };
    cudaEventQuery_fn = [](cudaEvent_t) { return cudaSuccess; };
    cudaEventSynchronize_fn = [](cudaEvent_t) { return cudaSuccess; };
    cudaEventDestroy_fn = [](cudaEvent_t) { return cudaSuccess; };
    cudaMemcpyAsync_fn = [](void *dst, const void *src, size_t size, cudaMemcpyKind, cudaStream_t) {
        std::memcpy(dst, src, size);
        return cudaSuccess;
    };
}

int main(int argc, char **argv) {
    assert(argc == 3);
    std::string uri0 = argv[1];
    std::string uri1 = argv[2];

    stub_cuda_on_cpu();
    assert(hdfs_available());

    auto [size0, hdr0] = hdfs_read_header_bytes(uri0);
    auto [size1, hdr1] = hdfs_read_header_bytes(uri1);
    assert(size0 > static_cast<int64_t>(hdr0.size()));
    assert(size1 > static_cast<int64_t>(hdr1.size()));

    // Unaligned tensors across two files:
    // file 0: tiny (6 B), page_minus_one (4095 B), page_plus_one (4097 B), odd_middle (12345 B)
    // file 1: 8 x 32 KiB tensors to force staging & device ring-buffer reuse
    std::vector<size_t> f0_sizes = {6, 4095, 4097, 12345};
    std::vector<TensorInfo> tensors;
    size_t off = hdr0.size();
    for (size_t sz : f0_sizes) {
        tensors.push_back({0, off, sz, {0}});
        off += sz;
    }
    assert(off == static_cast<size_t>(size0));

    off = hdr1.size();
    for (int i = 0; i < 8; ++i) {
        tensors.push_back({1, off, 32768, {0}});
        off += 32768;
    }
    assert(off == static_cast<size_t>(size1));

    size_t max_aligned = ROUND_UP(size_t(32768), TENSOR_ALIGNMENT);
    size_t staging_size = 16 * PAGE_SIZE; // 64 KiB staging forces multiple ring wraps
    size_t device_size = 2 * max_aligned + 2 * TENSOR_ALIGNMENT;

    // Run two full cycles separated by cleanup() to verify process-level cleanup
    // leaves HostBufferCache and HDFSConnectionCache reusable for subsequent Loaders.
    for (int cycle = 0; cycle < 2; ++cycle) {
        Loader loader({uri0, uri1}, 0, 0, 1, 0, staging_size, device_size, max_aligned,
                      2 * PAGE_SIZE, 4, Backend::HDFS, tensors);

        std::vector<bool> seen(tensors.size(), false);
        for (size_t count = 0; count < tensors.size(); ++count) {
            UserReadyTensor ready = loader.next();
            assert(ready.tensor_id < tensors.size());
            assert(!seen[ready.tensor_id]);
            seen[ready.tensor_id] = true;
            assert(ready.size == tensors[ready.tensor_id].size);

            const auto *bytes = static_cast<const unsigned char*>(ready.data);
            for (size_t j = 0; j < ready.size; ++j) {
                auto expected = static_cast<unsigned char>((ready.tensor_id * 37 + j * 13 + 7) & 0xFF);
                if (bytes[j] != expected) {
                    std::cerr << "Mismatch at tensor " << ready.tensor_id << " byte " << j
                              << ": got " << int(bytes[j]) << " expected " << int(expected) << "\n";
                    return 1;
                }
            }
            loader.release(ready.tensor_id);
        }
        loader.close();
        cleanup();
    }
    return 0;
}
