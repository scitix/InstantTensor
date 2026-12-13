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

// Simulate rank 1 receiving enough tensors to reuse the P2P event slots.
static void test_pipelined_receives() {
    constexpr int64_t tensor_count = 24;
    struct MockEvent { int64_t sequence; void *destination; };
    static int64_t submitted = 0;
    static void *receive_buffer = nullptr;
    nccl_binding::lib_handle = reinterpret_cast<void*>(2);
    ncclRecv_fn = [](void *dst, size_t size, ncclDataType_t, int peer, ncclComm_t, cudaStream_t) {
        assert(peer == 0 && size == 16);
        receive_buffer = dst;
        return ncclSuccess;
    };
    cudaEventCreateWithFlags_fn = [](cudaEvent_t *event, unsigned) {
        *event = new MockEvent{};
        return cudaSuccess;
    };
    cudaEventRecord_fn = [](cudaEvent_t event, cudaStream_t) {
        auto &pending = *static_cast<MockEvent*>(event);
        assert(!pending.destination);
        pending = {++submitted, receive_buffer};
        return cudaSuccess;
    };
    cudaEventQuery_fn = [](cudaEvent_t event) {
        auto &pending = *static_cast<MockEvent*>(event);
        // Each receive except the last needs a later submission to complete.
        if (pending.sequence == submitted && submitted < tensor_count) return cudaErrorNotReady;
        memset(pending.destination, pending.sequence, 16);
        pending.destination = nullptr;
        return cudaSuccess;
    };
    cudaEventDestroy_fn = [](cudaEvent_t event) {
        delete static_cast<MockEvent*>(event);
        return cudaSuccess;
    };

    // Rank 1 claims from rank 0 but requests transfer MSNs from rank 2.
    Loader receiver({"unused"}, 0,1,3,1,4096,4096,16,4096,2,Backend::MMAP,
                    std::vector<TensorInfo>(tensor_count, {0,0,16,{0,1}}));
    auto claim = receiver.take_control().value();
    assert(claim.peer_rank == 0 && claim.message.kind == TENSOR_CLAIM_REQUEST);
    assert(claim.message.source_rank == 1 && claim.message.destination_rank == 0);
    receiver.receive_control({TENSOR_CLAIM_RESPONSE, -1, 0, 1});
    for (int64_t id = 0; id < tensor_count; ++id)
        receiver.receive_control({TRANSFER_REQUEST, id, 0, 1});
    for (int64_t id = 0; id < tensor_count; ++id) {
        auto request = receiver.take_control().value();
        assert(request.peer_rank == 2 && request.message.kind == TRANSFER_MSN_REQUEST);
        assert(request.message.tensor_id == id);
    }
    // A missing MSN must hold back every later grant.
    for (int64_t id = tensor_count - 1; id >= 0; --id)
        receiver.receive_control({TRANSFER_MSN_GRANT, id, 0, 1, 0, 0, id, id, id});
    for (size_t id = 0; id < tensor_count; ++id) {
        auto tensor = receiver.next();
        assert(tensor.tensor_id == id && *static_cast<unsigned char*>(tensor.data) == id + 1);
        receiver.release(id);
    }
    assert(receiver.take_control()->message.kind == RANK_DONE);
    receiver.receive_control({FINISHED});
    receiver.close();
}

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
    test_pipelined_receives();
}
