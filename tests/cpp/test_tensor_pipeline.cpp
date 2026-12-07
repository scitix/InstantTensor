#include <instant_tensor/loader.hpp>
#include <cassert>
#include <cstring>
#include <atomic>

using namespace instanttensor;
namespace {
std::atomic<int> active{0}, maximum_active{0}, submissions{0}, aborts{0};
bool inject_error = false;
std::atomic<bool> allow_first{false};
class TestBackend final : public IOBackend {
    std::vector<int> pending;
public:
    using IOBackend::IOBackend;
    bool needs_host_buffer() const override { return true; }
    void open_files() override { for (auto &f : this->context.file_info) f.size = 16384; }
    void close_files() override {}
    IOSubmitStatus start_read_chunk(chunk_id_t id) override {
        ++submissions;
        if (inject_error) throw std::runtime_error("injected read submission failure");
        assert(++active <= 2);
        maximum_active = std::max(maximum_active.load(), active.load());
        this->pending.push_back(id);
        return IOSubmitStatus::Submitted;
    }
    void poll(std::vector<IOCompletion> &completed) override {
        for (auto it = this->pending.begin(); it != this->pending.end();) {
            auto &chunk = this->context.chunks[*it];
            // Hold the first chunk until the smaller tensor has completed IO.
            if (chunk.file_offset == 0 && (submissions < 4 || !allow_first)) {
                ++it; continue;
            }
            memset((char*)this->context.host_staging_buffer + chunk.io_state.window_offset,
                   chunk.file_offset >= 12288 ? 22 : 11, chunk.size);
            completed.push_back({chunk.io_state.io_request_id, {}});
            --active;
            it = this->pending.erase(it);
        }
    }
    void abort() override { ++aborts; this->pending.clear(); active = 0; }
};
}
namespace instanttensor {
std::unique_ptr<IOBackend> make_io_backend(Backend, IOContext &context) {
    return std::make_unique<TestBackend>(context);
}
void cleanup_io_backends() {}
}
#include "../../csrc/instant_tensor/loader.cpp"

int main() {
    cuda_binding::lib_handle = reinterpret_cast<void*>(2);
    cudaSetDevice_fn = [](int) { return cudaSuccess; };
    cudaMalloc_fn = [](void **ptr, size_t size) { *ptr = malloc(size); return cudaSuccess; };
    cudaFree_fn = [](void *ptr) { assert(active == 0); free(ptr); return cudaSuccess; };
    cudaHostRegister_fn = [](void*, size_t, unsigned) { return cudaSuccess; };
    cudaHostUnregister_fn = [](void*) { assert(active == 0); return cudaSuccess; };
    cudaStreamCreateWithFlags_fn = [](cudaStream_t *stream, unsigned) { *stream = reinterpret_cast<void*>(2); return cudaSuccess; };
    cudaStreamDestroy_fn = [](cudaStream_t) { return cudaSuccess; };
    cudaEventCreateWithFlags_fn = [](cudaEvent_t *event, unsigned) { *event = reinterpret_cast<void*>(2); return cudaSuccess; };
    cudaEventRecord_fn = [](cudaEvent_t,cudaStream_t) { return cudaSuccess; };
    cudaEventQuery_fn = [](cudaEvent_t) { return cudaSuccess; };
    cudaEventSynchronize_fn = [](cudaEvent_t) { return cudaSuccess; };
    cudaEventDestroy_fn = [](cudaEvent_t) { return cudaSuccess; };
    cudaMemcpyAsync_fn = [](void *dst,const void *src,size_t size,cudaMemcpyKind,cudaStream_t) {
        memcpy(dst,src,size); return cudaSuccess;
    };
    for (bool early_close : {false, true}) {
        submissions = maximum_active = 0;
        allow_first = early_close;
        Loader loader({"unused"}, 0,0,1,0,16384,24592,12288,4096,2,Backend::MMAP,
                      {{0,0,12288,{0}},{0,12288,4096,{0}}});
        if (!early_close) {
            auto first = loader.next();
            assert(first.tensor_id == 1 && first.size == 4096);
            for (size_t i=0; i<first.size; ++i) assert(((char*)first.data)[i] == 22);
            loader.release(first.tensor_id);
            allow_first = true;
            auto second = loader.next();
            assert(second.tensor_id == 0 && second.size == 12288);
            for (size_t i=0; i<second.size; ++i) assert(((char*)second.data)[i] == 11);
            loader.release(second.tensor_id);
        }
        loader.close();
        assert(submissions == 4 && maximum_active == 2);
        assert(loader.storage_reads() == 2);
    }
    inject_error = true;
    Loader loader({"unused"}, 0,0,1,0,16384,24592,12288,4096,2,Backend::MMAP,
                  {{0,0,12288,{0}}});
    bool caught = false;
    try { loader.next(); } catch (const std::runtime_error &e) {
        caught = std::string(e.what()).find("injected") != std::string::npos;
    }
    assert(caught);
    try { loader.close(); } catch (const std::runtime_error&) {}
    assert(aborts > 0 && active == 0);
}
