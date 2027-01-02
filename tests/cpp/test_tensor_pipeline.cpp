#include <instant_tensor/loader.hpp>
#include <cassert>
#include <cstring>
#include <atomic>

using namespace instanttensor;
namespace {
std::atomic<int> active{0}, maximum_active{0}, submissions{0}, aborts{0};
bool inject_error = false;
std::vector<size_t> submitted_offsets;
size_t hold_completions_until = 0;
std::atomic<bool> allow_first{false};
class TestBackend final : public IOBackend {
    std::vector<int> pending;
public:
    using IOBackend::IOBackend;
    bool needs_host_buffer() const override { return true; }
    void open_files() override {
        for (auto &f : this->context.file_info) f.size = std::max<size_t>(16384, this->context.staging_size);
    }
    void close_files() override {}
    IOSubmitStatus start_read_chunk(int slot_id) override {
        const auto &chunk = this->context.chunks[slot_id];
        assert(chunk.bytes_completed == 0);
        assert(chunk.aligned_size == ROUND_UP(chunk.logical_size, PAGE_SIZE));
        assert(chunk.staging_buffer_offset + chunk.aligned_size <= this->context.staging_size);
        ++submissions;
        submitted_offsets.push_back(chunk.file_offset);
        if (inject_error) throw std::runtime_error("injected read submission failure");
        assert(++active <= static_cast<int>(this->context.io_depth));
        maximum_active = std::max(maximum_active.load(), active.load());
        this->pending.push_back(slot_id);
        return IOSubmitStatus::Submitted;
    }
    void poll(std::vector<IOCompletion> &completed) override {
        if (submitted_offsets.size() < hold_completions_until) return;
        for (auto it = this->pending.begin(); it != this->pending.end();) {
            auto &chunk = this->context.chunks[*it];
            // Hold the first chunk until the smaller tensor has completed IO.
            if (chunk.file_offset == 0 && (submissions < 4 || !allow_first)) {
                ++it; continue;
            }
            memset((char*)this->context.host_staging_buffer_entry.ptr + chunk.staging_buffer_offset,
                   chunk.file_offset >= 12288 ? 22 : 11, chunk.logical_size);
            chunk.bytes_completed = chunk.logical_size;
            completed.push_back({*it, {}});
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

// Drive the coordinator queues without opening TCP connections.
class MockControlTransport {
    Loader &loader;
public:
    explicit MockControlTransport(Loader &loader) : loader(loader) {}

    void mark_aborted() { this->loader.aborted = true; }

    void wait_for_empty_storage() {
        while (!this->loader.storage_io_drained) {
            this->loader.check_error();
            std::this_thread::yield();
        }
        assert(!this->loader.device_tensors_drained);
    }

    RoutedControlMessage pop_outgoing() {
        RoutedControlMessage message;
        while (!this->loader.control_send_queue.pop(message)) {
            this->loader.check_error();
            std::this_thread::yield();
        }
        return message;
    }

    void push_incoming(ControlMessage message) {
        this->loader.control_recv_queue.push(message);
    }
};
}
#include "../../csrc/instant_tensor/loader.cpp"

template<size_t BlockSize>
static void test_channel_blocks() {
    Channel<size_t, BlockSize> channel;
    size_t value = 0;
    assert(!channel.pop(value));
    for (size_t i = 0; i < 2 * BlockSize; ++i) {
        channel.push(i);
        assert(channel.pop(value) && value == i);
        assert(!channel.pop(value));
    }

    // Cross block boundaries while both ends are active.
    constexpr size_t count = 100003;
    std::thread producer([&] {
        for (size_t i = 0; i < count; ++i) channel.push(i);
    });
    for (size_t i = 0; i < count; ++i) {
        while (!channel.pop(value)) std::this_thread::yield();
        assert(value == i);
    }
    producer.join();
    assert(!channel.pop(value));
}

static void test_channel_partial_drain() {
    std::weak_ptr<int> pending;
    {
        Channel<std::shared_ptr<int>> channel;
        for (int i = 0; i < 10; ++i) channel.push(std::make_shared<int>(i));
        auto last = std::make_shared<int>(10);
        pending = last;
        channel.push(std::move(last));
        std::shared_ptr<int> value;
        for (int i = 0; i < 5; ++i) assert(channel.pop(value) && *value == i);
        assert(!pending.expired());
    }
    assert(pending.expired());
}

static void test_fewest_pending_chunks_first() {
    // Hold A0 while each B chunk finishes immediately. B should get the
    // next two slots as well, even though A has more chunks to submit.
    submissions = 0;
    submitted_offsets.clear();
    allow_first = true;
    Loader loader({"unused"}, 0, 0, {0}, 0, 24576, 32768, 12288, 4096, 2, Backend::MMAP,
                  {{0, 0, 12288, {0}}, {0, 12288, 12288, {0}}});
    loader.close();
    assert((submitted_offsets == std::vector<size_t>{0, 12288, 16384, 20480, 4096, 8192}));
}

static void test_tensor_submission_limit() {
    // Hold all completions until tensor 0 submits its second chunk and
    // the next tensor takes its place in the submission window.
    constexpr size_t tensor_count = MAX_SUBMITTING_FUSED_TENSORS + 1;
    constexpr size_t io_depth = MAX_SUBMITTING_FUSED_TENSORS + 2;
    submissions = 0;
    submitted_offsets.clear();
    allow_first = true;
    hold_completions_until = io_depth;
    std::vector<FusedTensor> tensors;
    for (size_t id = 0; id < tensor_count; ++id) tensors.push_back({0, id * 8192, 8192, {0}});
    Loader loader({"unused"}, 0, 0, {0}, 0, tensor_count * 8192, 32768, 8192, 4096, io_depth,
                  Backend::MMAP, std::move(tensors));
    loader.close();
    hold_completions_until = 0;
    assert(submitted_offsets.size() == 2 * tensor_count);
    for (size_t id = 0; id < MAX_SUBMITTING_FUSED_TENSORS; ++id) assert(submitted_offsets[id] == id * 8192);
    assert(submitted_offsets[MAX_SUBMITTING_FUSED_TENSORS] == 4096);
    assert(submitted_offsets[MAX_SUBMITTING_FUSED_TENSORS + 1] == MAX_SUBMITTING_FUSED_TENSORS * 8192);
}

static void test_staging_claims() {
    nccl_binding::lib_handle = reinterpret_cast<void*>(2);
    submissions = 0;
    allow_first = false;
    Loader loader({"unused"}, 0, 1, {0, 1}, 1, 16384, 32768, 12288, 4096, 2, Backend::MMAP,
                  {{0, 0, 12288, {1}}, {0, 12288, 4096, {1}}});
    MockControlTransport transport(loader);
    auto first = transport.pop_outgoing().message;
    assert(first.kind == TENSOR_CLAIM_REQUEST && first.tensor_claim_request.bytes == 16384);
    transport.push_incoming(ControlMessage::claim_response(0, 1, {0, 1}));
    // Both allocations must be charged even though the first read is still pending.
    auto second = transport.pop_outgoing().message;
    assert(second.kind == TENSOR_CLAIM_REQUEST && second.tensor_claim_request.bytes == 0);
    transport.push_incoming(ControlMessage::claim_response(0, 1, {}));
    allow_first = true;
    for (int i = 0; i < 2; ++i) loader.release(loader.next().tensor_id);
    assert(transport.pop_outgoing().message.kind == RANK_DONE);
    assert(loader.storage_reads() == 2);
    transport.push_incoming({FINISHED});
    loader.close();
}

// Simulate rank 1 receiving enough tensors to reuse the P2P event slots.
static void test_pipelined_receives() {
    constexpr int64_t depth = TWO_SIDED_TRANSFER_DEPTH;
    constexpr int64_t tensor_count = 3 * depth;
    struct MockEvent { int64_t sequence; void *destination; };
    static int64_t submitted = 0, completed = 0;
    static void *receive_buffer = nullptr;
    static cudaStream_t streams[2]{};
    static auto comm_index = [](int64_t id) { return id < depth ? 0 : (id - depth) % 2; };
    auto create_stream = cudaStreamCreateWithFlags_fn;
    static std::atomic<uintptr_t> next_stream{1};
    cudaStreamCreateWithFlags_fn = [](cudaStream_t *stream, unsigned) {
        *stream = reinterpret_cast<void*>(next_stream++);
        return cudaSuccess;
    };
    nccl_binding::lib_handle = reinterpret_cast<void*>(2);
    ncclRecv_fn = [](void *dst, size_t size, ncclDataType_t, int peer, ncclComm_t comm, cudaStream_t stream) {
        assert(peer == 0 && size == 16);
        assert(submitted - completed < depth);
        const auto index = comm_index(submitted);
        assert(comm == reinterpret_cast<void*>(index + 1));
        if (!streams[index]) streams[index] = stream;
        assert(streams[index] == stream && streams[1 - index] != stream);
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
        // Fill the shared depth on comm 0. Hold its first recycled slot
        // until comm 1 completes a receive and frees a shared slot.
        if (pending.sequence == depth + 1 && submitted <= 2 * depth) return cudaErrorNotReady;
        if (submitted - completed < depth && submitted < tensor_count) return cudaErrorNotReady;
        ++completed;
        memset(pending.destination, pending.sequence, 16);
        pending.destination = nullptr;
        return cudaSuccess;
    };
    cudaEventDestroy_fn = [](cudaEvent_t event) {
        delete static_cast<MockEvent*>(event);
        return cudaSuccess;
    };

    // Rank 1 claims from rank 0 but requests transfer MSNs from rank 2.
    Loader receiver({"unused"}, 0, 1, {0, 1, 0}, 1, 4096, 4096, 16, 4096, 2, Backend::MMAP,
                    std::vector<FusedTensor>(tensor_count, {0,0,16,{0,1}}));
    MockControlTransport transport(receiver);
    auto claim = transport.pop_outgoing();
    assert(claim.peer_rank == 0 && claim.message.kind == TENSOR_CLAIM_REQUEST);
    assert(claim.message.source_rank == 1 && claim.message.destination_rank == 0);
    transport.push_incoming({TENSOR_CLAIM_RESPONSE, -1, 0, 1});
    for (int64_t id = 0; id < tensor_count; ++id)
        transport.push_incoming({TRANSFER_REQUEST, id, 0, 1});
    for (int64_t id = 0; id < tensor_count; ++id) {
        auto request = transport.pop_outgoing();
        assert(request.peer_rank == 2 && request.message.kind == TRANSFER_MSN_REQUEST);
        assert(request.message.tensor_id == id);
    }
    // A missing local MSN delays receives, but must never delay forwarding the grant.
    for (int64_t id = tensor_count - 1; id >= 0; --id) {
        ControlMessage grant{TRANSFER_MSN_GRANT, id, 0, 1};
        grant.transfer_msn_grant.msn = {id + 20, id + 10, id, comm_index(id)};
        transport.push_incoming(grant);
        auto forwarded = transport.pop_outgoing();
        assert(forwarded.peer_rank == 0 && forwarded.message.pack() == grant.pack());
    }
    std::array<bool, tensor_count> seen{};
    for (size_t i = 0; i < tensor_count; ++i) {
        auto tensor = receiver.next();
        size_t id = tensor.tensor_id;
        assert(id < tensor_count && !seen[id]);
        if (i == depth) assert(id == depth + 1);
        assert(*static_cast<unsigned char*>(tensor.data) == id + 1);
        seen[id] = true;
        receiver.release(id);
    }
    assert(transport.pop_outgoing().message.kind == RANK_DONE);
    transport.push_incoming({FINISHED});
    receiver.close();
    cudaStreamCreateWithFlags_fn = create_stream;
    ncclRecv_fn = [](void*, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t) { return ncclSuccess; };
}

// Reserve both phase-0 slots. The third request can advance only after close
// has reclaimed tensor 0, making its delayed release deterministically stale.
static void test_release_after_close_reclaims_slot() {
    cudaEventRecord_fn = [](cudaEvent_t, cudaStream_t) { return cudaSuccess; };
    cudaEventQuery_fn = [](cudaEvent_t) { return cudaSuccess; };
    Loader receiver({"unused"}, 0, 1, {0, 1, 0}, 1, 4096, 48, 16, 4096, 2, Backend::MMAP,
                    std::vector<FusedTensor>(3, {0, 0, 16, {0, 1}}));
    MockControlTransport transport(receiver);
    assert(transport.pop_outgoing().message.kind == TENSOR_CLAIM_REQUEST);
    transport.push_incoming({TENSOR_CLAIM_RESPONSE, -1, 0, 1});
    for (int id = 0; id < 3; ++id) transport.push_incoming({TRANSFER_REQUEST, id, 0, 1});
    for (int id = 0; id < 2; ++id) {
        auto request = transport.pop_outgoing().message;
        assert(request.kind == TRANSFER_MSN_REQUEST && request.tensor_id == id);
    }
    ControlMessage first_grant{TRANSFER_MSN_GRANT, 0, 0, 1};
    first_grant.transfer_msn_grant.msn = {};
    transport.push_incoming(first_grant);
    assert(transport.pop_outgoing().message.kind == TRANSFER_MSN_GRANT);
    auto first = receiver.next();
    assert(first.tensor_id == 0);
    receiver.request_close();
    auto third = transport.pop_outgoing().message;
    assert(third.kind == TRANSFER_MSN_REQUEST && third.tensor_id == 2);
    receiver.release(first.tensor_id);
    for (int id = 1; id < 3; ++id) {
        ControlMessage grant{TRANSFER_MSN_GRANT, id, 0, 1};
        grant.transfer_msn_grant.msn = {id, id, id};
        transport.push_incoming(grant);
        assert(transport.pop_outgoing().message.kind == TRANSFER_MSN_GRANT);
    }
    assert(transport.pop_outgoing().message.kind == RANK_DONE);
    transport.push_incoming({FINISHED});
    receiver.close();
}

// Pause polling the first receive. A failure that becomes visible during
// the poll must prevent submission of the already queued second receive.
static void test_failure_during_transfer_poll() {
    static std::atomic<bool> polling{false}, aborted{false};
    static int receives = 0;
    ncclRecv_fn = [](void*, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t) {
        ++receives;
        return ncclSuccess;
    };
    cudaEventQuery_fn = [](cudaEvent_t) {
        polling = true;
        while (!aborted) std::this_thread::yield();
        return cudaErrorNotReady;
    };
    Loader receiver({"unused"}, 0, 1, {0, 1, 0}, 1, 4096, 4096, 16, 4096, 2, Backend::MMAP,
                    std::vector<FusedTensor>(3, {0, 0, 16, {0, 1}}));
    MockControlTransport transport(receiver);
    assert(transport.pop_outgoing().message.kind == TENSOR_CLAIM_REQUEST);
    transport.push_incoming({TENSOR_CLAIM_RESPONSE, -1, 0, 1});
    for (int id = 0; id < 2; ++id) {
        transport.push_incoming({TRANSFER_REQUEST, id, 0, 1});
        assert(transport.pop_outgoing().message.kind == TRANSFER_MSN_REQUEST);
        ControlMessage grant{TRANSFER_MSN_GRANT, id, 0, 1};
        grant.transfer_msn_grant.msn = {id, id, id};
        transport.push_incoming(grant);
        assert(transport.pop_outgoing().message.kind == TRANSFER_MSN_GRANT);
    }
    // The device manager handles this request after enqueuing both grants.
    transport.push_incoming({TRANSFER_REQUEST, 2, 0, 1});
    assert(transport.pop_outgoing().message.tensor_id == 2);
    while (!polling) std::this_thread::yield();
    receiver.fail("injected P2P failure");
    aborted = true;
    try {
        transport.mark_aborted();
        receiver.close();
        assert(false);
    } catch (const std::runtime_error &error) {
        assert(std::string(error.what()) == "injected P2P failure");
    }
    assert(receives == 1);
}

// Rank 1 receives from rank 0 and forwards to ranks 2 and 3. Reverse both control
// streams and hold each pair of GPU events until both slots are in flight.
static void test_one_sided_forwarding() {
    constexpr int64_t count = 8;
    static void *pool = nullptr;
    static const auto caller = std::this_thread::get_id();
    static std::thread::id registration_thread;
    static cudaStream_t setup_stream = nullptr, put_stream = nullptr, wait_stream = nullptr;
    static std::atomic<int64_t> puts{0}, waits{0}, puts_complete{0}, waits_complete{0};
    struct Event { bool put; int64_t sequence; };
    ncclGetVersion_fn = [](int *version) { *version = 23207; return ncclSuccess; };
    ncclCommQueryProperties_fn = [](ncclComm_t comm, ncclCommProperties_t *props) {
        assert(comm == reinterpret_cast<void*>(1));
        // Even a newer runtime must see the ABI that matches our buffer.
        assert(props->version == 22907 && props->size == 56 && props->magic == 0xcafebeef);
        props->hostRmaSupport = true;
        return ncclSuccess;
    };
    ncclMemAlloc_fn = [](void **ptr, size_t bytes) {
        *ptr = pool = malloc(bytes);
        return ncclSuccess;
    };
    ncclMemFree_fn = [](void *ptr) {
        assert(!pool);
        free(ptr);
        return ncclSuccess;
    };
    ncclCommWindowRegister_fn = [](ncclComm_t, void *ptr, size_t bytes, ncclWindow_t *window, int flags) {
        registration_thread = std::this_thread::get_id();
        assert(registration_thread != caller);
        assert(ptr == pool && bytes == 4096 && flags == NCCL_WIN_COLL_SYMMETRIC);
        *window = ptr;
        return ncclSuccess;
    };
    ncclCommWindowDeregister_fn = [](ncclComm_t, ncclWindow_t window) {
        assert(puts_complete == 2 * count && waits_complete == count && window == pool);
        pool = nullptr;
        return ncclSuccess;
    };
    ncclPutSignal_fn = [](const void *src, size_t size, ncclDataType_t, int peer, ncclWindow_t window,
                           size_t offset, int signal, int ctx, unsigned flags, ncclComm_t, cudaStream_t stream) {
        assert(std::this_thread::get_id() == registration_thread && stream == setup_stream);
        assert(peer == 2 + puts / count && window == pool && size == 16 && !signal && !ctx && !flags);
        const int64_t id = count - 1 - puts % count;
        assert(offset == 256 + 16 * id && static_cast<char*>(pool) + offset != src);
        assert(*static_cast<const char*>(src) == id + 1);
        assert(stream != wait_stream && (!put_stream || put_stream == stream));
        put_stream = stream;
        ++puts;
        assert(puts - puts_complete <= 2);
        return ncclSuccess;
    };
    ncclSignal_fn = [](int peer, int signal, int ctx, unsigned flags, ncclComm_t, cudaStream_t stream) {
        assert(std::this_thread::get_id() == registration_thread);
        assert(peer == 1 && !signal && !ctx && !flags);
        setup_stream = stream;
        return ncclSuccess;
    };
    ncclWaitSignal_fn = [](int n, ncclWaitSignalDesc_t *desc, ncclComm_t, cudaStream_t stream) {
        assert(std::this_thread::get_id() == registration_thread);
        assert(n == 1 && desc->opCnt == 1 && !desc->sigIdx && !desc->ctx);
        if (desc->peer == 1) {
            assert(stream == setup_stream);
            return ncclSuccess;
        }
        assert(desc->peer == 0);
        assert(stream != put_stream && (!wait_stream || wait_stream == stream));
        wait_stream = stream;
        ++waits;
        assert(waits - waits_complete <= 2);
        return ncclSuccess;
    };
    cudaStreamCreateWithFlags_fn = [](cudaStream_t *stream, unsigned) { *stream = new int; return cudaSuccess; };
    cudaStreamDestroy_fn = [](cudaStream_t stream) { delete static_cast<int*>(stream); return cudaSuccess; };
    cudaEventCreateWithFlags_fn = [](cudaEvent_t *e, unsigned) { *e = new Event{}; return cudaSuccess; };
    cudaEventDestroy_fn = [](cudaEvent_t e) { delete static_cast<Event*>(e); return cudaSuccess; };
    cudaEventRecord_fn = [](cudaEvent_t e, cudaStream_t stream) {
        auto &event = *static_cast<Event*>(e);
        assert(!event.sequence);
        event = {stream == put_stream, stream == put_stream ? puts.load() : waits.load()};
        return cudaSuccess;
    };
    cudaEventQuery_fn = [](cudaEvent_t e) {
        auto &event = *static_cast<Event*>(e);
        const auto submitted = event.put ? puts.load() : waits.load();
        if (event.sequence % 2 && submitted == event.sequence) return cudaErrorNotReady;
        auto &completed = event.put ? puts_complete : waits_complete;
        assert(++completed == event.sequence);
        event.sequence = 0;
        return cudaSuccess;
    };

    Loader middle({"unused"}, 0, 1, {0, 1, 2, 1}, 1, 4096, 4096, 16, 4096, 2, Backend::MMAP,
                  std::vector<FusedTensor>(count, {0,0,16,{0,1,2,3}}), false, TransferBackend::NCCL_ONE_SIDED);
    MockControlTransport transport(middle);
    assert(transport.pop_outgoing().message.kind == TENSOR_CLAIM_REQUEST);
    transport.push_incoming({TENSOR_CLAIM_RESPONSE, -1, 0, 1});
    for (int64_t id = 0; id < count; ++id)
        transport.push_incoming({TRANSFER_REQUEST, id, 0, 1});
    for (int64_t id = 0; id < count; ++id) {
        auto ready = transport.pop_outgoing();
        assert(ready.peer_rank == 0 && ready.message.kind == TRANSFER_READY);
        assert(ready.message.tensor_id == id);
        memset(static_cast<char*>(pool) + ready.message.transfer_ready.destination_offset, id + 1, 16);
    }
    assert(waits == 0);
    for (int64_t id = count - 1; id >= 0; --id) {
        ControlMessage written{TRANSFER_WRITTEN, id, 0, 1};
        written.transfer_written.peer_sequence = id;
        transport.push_incoming(written);
    }
    for (int64_t id = 0; id < count; ++id) {
        auto tensor = middle.next();
        assert(waits_complete > id && tensor.tensor_id == static_cast<size_t>(id));
        middle.release(id);
        for (int peer : {2, 3}) {
            auto request = transport.pop_outgoing();
            assert(request.peer_rank == peer && request.message.kind == TRANSFER_REQUEST && request.message.tensor_id == id);
        }
    }
    assert(puts == 0);
    // Delay the local branch until every remote put has completed. The source
    // must remain live, and both peer sequences must start at zero.
    for (int peer : {2, 3}) {
        for (int64_t id = count - 1; id >= 0; --id) {
            ControlMessage ready{TRANSFER_READY, id, 1, peer};
            ready.transfer_ready.destination_offset = 256 + 16 * id;
            transport.push_incoming(ready);
        }
        for (int64_t sequence = 0; sequence < count; ++sequence) {
            auto written = transport.pop_outgoing();
            assert(written.peer_rank == peer && written.message.kind == TRANSFER_WRITTEN);
            assert(written.message.tensor_id == count - 1 - sequence);
            assert(written.message.transfer_written.peer_sequence == sequence && puts_complete > (peer - 2) * count + sequence);
        }
    }
    assert(transport.pop_outgoing().message.kind == RANK_DONE);
    transport.push_incoming({FINISHED});
    middle.close();
}

// Keep a real pipeline WaitSignal event pending across an injected failure.
// A failed abort must leave the window allocation untouched, even on destruction.
static void test_failed_rma_teardown(bool abort_succeeds) {
    static std::atomic<bool> wait_pending;
    static void *allocation;
    static int frees;
    wait_pending = false;
    frees = 0;
    ncclMemAlloc_fn = [](void **ptr, size_t bytes) {
        *ptr = allocation = malloc(bytes);
        return ncclSuccess;
    };
    ncclMemFree_fn = [](void *ptr) {
        assert(!wait_pending && ptr == allocation);
        ++frees;
        free(ptr);
        return ncclSuccess;
    };
    ncclCommWindowRegister_fn = [](ncclComm_t, void *ptr, size_t, ncclWindow_t *window, int) {
        *window = ptr;
        return ncclSuccess;
    };
    ncclCommWindowDeregister_fn = [](ncclComm_t, ncclWindow_t) {
        assert(false && "cannot deregister a window after abort");
        return ncclSuccess;
    };
    ncclSignal_fn = [](int, int, int, unsigned, ncclComm_t, cudaStream_t) { return ncclSuccess; };
    ncclWaitSignal_fn = [](int, ncclWaitSignalDesc_t *desc, ncclComm_t, cudaStream_t) {
        if (desc->peer == 0) wait_pending = true;
        return ncclSuccess;
    };
    cudaEventRecord_fn = [](cudaEvent_t, cudaStream_t) { return cudaSuccess; };
    cudaEventQuery_fn = [](cudaEvent_t) { return cudaErrorNotReady; };
    {
        Loader receiver({"unused"}, 0, 1, {0, 1}, 1, 4096, 48, 16, 4096, 2, Backend::MMAP,
                        {{0, 0, 16, {0, 1}}}, false, TransferBackend::NCCL_ONE_SIDED);
        MockControlTransport transport(receiver);
        assert(transport.pop_outgoing().message.kind == TENSOR_CLAIM_REQUEST);
        transport.push_incoming({TENSOR_CLAIM_RESPONSE, -1, 0, 1});
        transport.push_incoming({TRANSFER_REQUEST, 0, 0, 1});
        assert(transport.pop_outgoing().message.kind == TRANSFER_READY);
        ControlMessage written{TRANSFER_WRITTEN, 0, 0, 1};
        written.transfer_written.peer_sequence = 0;
        transport.push_incoming(written);
        while (!wait_pending) std::this_thread::yield();
        receiver.fail("injected RMA failure");
        receiver.request_close();
        if (abort_succeeds) wait_pending = false;
        try {
            if (abort_succeeds) transport.mark_aborted();
            receiver.close();
            assert(false);
        } catch (const std::runtime_error &error) {
            assert(std::string(error.what()) == "injected RMA failure");
        }
    }
    assert(frees == int(abort_succeeds));
    if (!abort_succeeds) free(allocation);  // Release the mock's backing store.
}

static void test_one_sided_preflight() {
    const auto get_version = ncclGetVersion_fn;
    const auto query = ncclCommQueryProperties_fn;
    assert(nccl_one_sided_unavailable_reason(1).empty());
    ncclCommQueryProperties_fn = nullptr;
    assert(nccl_one_sided_unavailable_reason(1).find("host RMA APIs") != string::npos);
    static int runtime_version = 22903;
    ncclGetVersion_fn = [](int *version) { *version = runtime_version; return ncclSuccess; };
    ncclCommQueryProperties_fn = [](ncclComm_t, ncclCommProperties_t *props) {
        assert(runtime_version == 22907);
        props->hostRmaSupport = false;
        return ncclSuccess;
    };
    assert(nccl_one_sided_unavailable_reason(1).find("22903") != string::npos);
    runtime_version = 22907;
    assert(nccl_one_sided_unavailable_reason(1).find("host RMA support on this communicator") != string::npos);
    ncclGetVersion_fn = get_version;
    ncclCommQueryProperties_fn = query;
}

// No payloads. The coordinator must keep TCP alive until the asynchronous
// registration either succeeds or fails, even on immediate close.
static void test_one_sided_startup() {
    enum class Scenario { StreamError, NullWindow, SignalError, PeerFailure, Success };
    static Scenario scenario;
    static const auto caller = std::this_thread::get_id();
    static bool eager_window = false;
    static int signals, waits, deregistrations, frees;
    static std::atomic<int> registrations;
    static std::atomic<bool> allow_registration{false};
    const auto create_stream = cudaStreamCreateWithFlags_fn;
    const auto cuda_error = cudaGetErrorString_fn;
    const auto nccl_error = ncclGetErrorString_fn;
    cudaGetErrorString_fn = [](cudaError_t) { return "mock stream failure"; };
    ncclGetErrorString_fn = [](ncclResult_t) { return "mock signal failure"; };
    cudaStreamCreateWithFlags_fn = [](cudaStream_t *stream, unsigned) {
        // Only the one-sided worker needs a second stream.
        static thread_local int streams = 0;
        if (++streams == 2 && scenario == Scenario::StreamError) return static_cast<cudaError_t>(1);
        *stream = new int;
        return cudaSuccess;
    };
    ncclMemAlloc_fn = [](void **ptr, size_t bytes) { *ptr = malloc(bytes); return ncclSuccess; };
    ncclMemFree_fn = [](void *ptr) { ++frees; free(ptr); return ncclSuccess; };
    ncclCommWindowRegister_fn = [](ncclComm_t, void *ptr, size_t, ncclWindow_t *window, int) {
        assert((std::this_thread::get_id() == caller) == eager_window);
        ++registrations;
        registrations.notify_one();
        allow_registration.wait(false);
        *window = scenario == Scenario::NullWindow ? nullptr : ptr;
        return ncclSuccess;
    };
    ncclCommWindowDeregister_fn = [](ncclComm_t, ncclWindow_t) {
        ++deregistrations;
        return ncclSuccess;
    };
    ncclSignal_fn = [](int, int, int, unsigned, ncclComm_t, cudaStream_t) {
        assert((std::this_thread::get_id() == caller) == eager_window);
        ++signals;
        return scenario == Scenario::SignalError ? static_cast<ncclResult_t>(1) : ncclSuccess;
    };
    ncclWaitSignal_fn = [](int, ncclWaitSignalDesc_t*, ncclComm_t, cudaStream_t) {
        ++waits;
        return ncclSuccess;
    };
    for (auto test : {Scenario::StreamError, Scenario::NullWindow,
                      Scenario::SignalError, Scenario::PeerFailure, Scenario::Success}) {
        scenario = test;
        registrations = signals = waits = deregistrations = frees = 0;
        allow_registration = test != Scenario::Success && test != Scenario::PeerFailure;
        std::string error;
        try {
            Loader loader({"unused"}, 0, 1, {0, 1}, 1, 4096, 48, 16, 4096, 2, Backend::MMAP,
                          {}, false, TransferBackend::NCCL_ONE_SIDED);
            MockControlTransport transport(loader);
            loader.request_close();
            if (test == Scenario::Success || test == Scenario::PeerFailure) {
                registrations.wait(0);
                assert(transport.pop_outgoing().message.kind == TENSOR_CLAIM_REQUEST);
                transport.push_incoming({TENSOR_CLAIM_RESPONSE, -1, 0, 1});
                transport.wait_for_empty_storage();
                if (test == Scenario::PeerFailure) loader.fail("peer failed during registration");
                allow_registration = true;
                allow_registration.notify_one();
            }
            if (test == Scenario::Success) {
                assert(transport.pop_outgoing().message.kind == RANK_DONE);
                transport.push_incoming({FINISHED});
            }
            // In failure cases the TCP worker aborts before native close.
            if (test != Scenario::Success) transport.mark_aborted();
            loader.close();
        } catch (const std::runtime_error &e) {
            error = e.what();
        }
        if (test == Scenario::StreamError) assert(error.find("mock stream failure") != std::string::npos);
        else if (test == Scenario::NullWindow) assert(error.find("host RMA") != std::string::npos);
        else if (test == Scenario::SignalError) assert(error.find("mock signal failure") != std::string::npos);
        else if (test == Scenario::PeerFailure) assert(error == "peer failed during registration");
        else assert(error.empty());
        assert(registrations == int(test != Scenario::StreamError));
        assert(signals == int(test == Scenario::SignalError || test == Scenario::Success));
        assert(waits == int(test == Scenario::Success));
        assert(deregistrations == int(test == Scenario::Success) && frees == 1);
    }

    // Without claims, only eager host registration pins pages. Both window
    // modes still register and warm up exactly once, even on an idle rank.
    const auto host_register = cudaHostRegister_fn;
    static int host_chunks;
    constexpr size_t chunk = CUDA_HOST_REGISTRATION_CHUNK_SIZE;
    cudaHostRegister_fn = [](void*, size_t bytes, unsigned) {
        assert(std::this_thread::get_id() == caller);
        assert(bytes == (host_chunks == 0 ? chunk : PAGE_SIZE));
        ++host_chunks;
        return cudaSuccess;
    };
    scenario = Scenario::Success;
    allow_registration = true;
    for (bool host : {false, true}) for (bool window : {false, true}) {
        setenv("INSTANTTENSOR_EXP_HOST_REGISTER_ON_OPEN", host ? "1" : "0", 1);
        setenv("INSTANTTENSOR_EXP_WINDOW_REGISTER_ON_OPEN", window ? "1" : "0", 1);
        eager_window = window;
        host_chunks = registrations = signals = waits = deregistrations = frees = 0;
        Loader loader({"unused"}, 0, 1, {0, 1}, 1, chunk + PAGE_SIZE, 48, 16, 4096, 2, Backend::MMAP,
                      {}, false, TransferBackend::NCCL_ONE_SIDED);
        assert(host_chunks == (host ? 2 : 0));
        if (window) assert(registrations == 1 && signals == 1 && waits == 1);
        MockControlTransport transport(loader);
        assert(transport.pop_outgoing().message.kind == TENSOR_CLAIM_REQUEST);
        transport.push_incoming(ControlMessage::claim_response(0, 1, {}));
        assert(transport.pop_outgoing().message.kind == RANK_DONE);
        transport.push_incoming({FINISHED});
        loader.close();
        assert(registrations == 1 && signals == 1 && waits == 1);
        assert(deregistrations == 1 && frees == 1);
    }
    scenario = Scenario::NullWindow;
    setenv("INSTANTTENSOR_EXP_HOST_REGISTER_ON_OPEN", "0", 1);
    setenv("INSTANTTENSOR_EXP_WINDOW_REGISTER_ON_OPEN", "1", 1);
    eager_window = true;
    frees = 0;
    try {
        Loader loader({"unused"}, 0, 1, {0, 1}, 1, 4096, 48, 16, 4096, 2, Backend::MMAP,
                      {}, false, TransferBackend::NCCL_ONE_SIDED);
        assert(false);
    } catch (const std::runtime_error &error) {
        assert(string(error.what()).find("host RMA") != string::npos);
    }
    assert(frees == 1);
    eager_window = false;
    cudaHostRegister_fn = host_register;
    unsetenv("INSTANTTENSOR_EXP_HOST_REGISTER_ON_OPEN");
    unsetenv("INSTANTTENSOR_EXP_WINDOW_REGISTER_ON_OPEN");
    cudaStreamCreateWithFlags_fn = create_stream;
    cudaGetErrorString_fn = cuda_error;
    ncclGetErrorString_fn = nccl_error;
}

static TCPBootstrap make_test_tcp_bootstrap() {
    int listener_fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    assert(listener_fd >= 0);
    sockaddr_in local{};
    local.sin_family = AF_INET;
    local.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t length = sizeof(local);
    assert(bind(listener_fd, reinterpret_cast<sockaddr*>(&local), length) == 0);
    assert(listen(listener_fd, 2) == 0);
    assert(getsockname(listener_fd, reinterpret_cast<sockaddr*>(&local), &length) == 0);
    TCPBootstrap tcp;
    tcp.listener_fd = listener_fd;
    tcp.endpoints = {{"127.0.0.1", ntohs(local.sin_port)}, {"127.0.0.1", 1}};
    tcp.magic = 42;
    return tcp;
}

// The TCP worker must already be running when device pool allocation fails.
// No coordinator exists yet to send FAILED on the constructor's behalf.
static void test_tcp_buffer_init_failure() {
    auto tcp = make_test_tcp_bootstrap();
    const int listener_fd = tcp.listener_fd;
    bool aborted = false;
    tcp.abort = [&] { aborted = true; };
    const auto error_string = ncclGetErrorString_fn;
    ncclGetErrorString_fn = [](ncclResult_t) { return "injected allocation failure"; };
    ncclMemAlloc_fn = [](void**, size_t) { return static_cast<ncclResult_t>(1); };
    try {
        Loader loader({"unused"}, 0, 0, {0, 1}, 1, 4096, 48, 16, 4096, 2, Backend::MMAP,
                      {}, false, TransferBackend::NCCL_ONE_SIDED, TransferPolicy::MEMORY_FIRST, std::move(tcp));
        assert(false);
    } catch (const std::runtime_error &error) {
        assert(string(error.what()).find("injected allocation failure") != string::npos);
    }
    assert(aborted);
    assert(::close(listener_fd) == 0);
    ncclGetErrorString_fn = error_string;
}

// Run the native TCP worker with a local failure and no peer connections.
// Its abort callback must finish before close can release the RMA pool.
static void test_native_tcp_abort(bool abort_fails) {
    static std::atomic<bool> registered, abort_completed, freed;
    static void *allocation;
    registered = abort_completed = freed = false;
    ncclMemAlloc_fn = [](void **ptr, size_t bytes) {
        *ptr = allocation = malloc(bytes);
        return ncclSuccess;
    };
    ncclMemFree_fn = [](void *ptr) {
        assert(abort_completed && ptr == allocation);
        free(ptr);
        freed = true;
        return ncclSuccess;
    };
    ncclCommWindowRegister_fn = [](ncclComm_t, void *ptr, size_t, ncclWindow_t *window, int) {
        *window = ptr;
        registered = true;
        registered.notify_one();
        return ncclSuccess;
    };
    ncclCommWindowDeregister_fn = [](ncclComm_t, ncclWindow_t) {
        assert(false && "a failed pipeline must not deregister the window");
        return ncclSuccess;
    };
    std::atomic<bool> abort_started{false}, allow_abort{false}, closed{false};
    auto tcp = make_test_tcp_bootstrap();
    const int listener_fd = tcp.listener_fd;
    tcp.abort = [&] {
        assert(!abort_started.exchange(true));
        abort_started.notify_one();
        allow_abort.wait(false);
        if (abort_fails) throw std::runtime_error("injected abort failure");
        abort_completed = true;
    };
    Loader loader({"unused"}, 0, 0, {0, 1}, 1, 4096, 48, 16, 4096, 2, Backend::MMAP,
                  {}, false, TransferBackend::NCCL_ONE_SIDED, TransferPolicy::MEMORY_FIRST, std::move(tcp));
    registered.wait(false);
    loader.fail("injected pipeline failure");
    std::thread closing([&] {
        try {
            loader.close();
            assert(false);
        } catch (const std::runtime_error &error) {
            auto reason = abort_fails ? "injected abort failure" : "injected pipeline failure";
            assert(string(error.what()).find(reason) != string::npos);
        }
        closed = true;
    });
    abort_started.wait(false);
    assert(!closed && !freed && !loader.communicator_aborted());
    allow_abort = true;
    allow_abort.notify_one();
    closing.join();
    assert(closed && freed == !abort_fails && loader.communicator_aborted() == !abort_fails);
    assert(::close(listener_fd) == 0); // Native close must leave the caller's listener open.
    if (abort_fails) free(allocation);
}

static void test_demand_host_registration() {
    auto original_register = cudaHostRegister_fn;
    auto original_unregister = cudaHostUnregister_fn;
    auto original_error_string = cudaGetErrorString_fn;
    static const auto caller = std::this_thread::get_id();
    static void *first = nullptr;
    static bool eager_host = false;
    static int registrations = 0, releases = 0;
    constexpr size_t chunk = CUDA_HOST_REGISTRATION_CHUNK_SIZE;
    const size_t capacity = chunk + PAGE_SIZE;
    cudaHostRegister_fn = [](void *ptr, size_t bytes, unsigned) {
        assert((std::this_thread::get_id() == caller) == eager_host);
        if (++registrations == 1) {
            assert(bytes == chunk);
            first = ptr;
            return cudaSuccess;
        }
        assert(ptr == (char*)first + chunk && bytes == PAGE_SIZE);
        return static_cast<cudaError_t>(1);
    };
    cudaGetErrorString_fn = [](cudaError_t) { return "injected registration error"; };
    cudaHostUnregister_fn = [](void *ptr) {
        assert(ptr == first);
        ++releases;
        return cudaSuccess;
    };
    setenv("INSTANTTENSOR_CACHE_BUFFER", "1", 1);
    // Two distinct end offsets in the same chunk need only one registration.
    // Reopening the cached pool must also leave the unused tail untouched.
    for (int i = 0; i < 2; ++i) {
        Loader loader({"unused"}, 0, 0, {0}, 0, capacity, 64, 16, 4096, 2, Backend::MMAP,
                      {{0, 4096, 16, {0}}, {0, 8192, 16, {0}}});
        loader.release(loader.next().tensor_id);
        loader.release(loader.next().tensor_id);
        loader.close();
        assert(registrations == 1 && releases == 0);
    }

    // Reusing this larger allocation must not inflate the 16 KiB claim budget.
    test_staging_claims();
    assert(registrations == 1 && releases == 0);

    // The cached prefix can be copied before registration of the tail fails.
    // No bytes from the unregistered tail may be submitted.
    auto original_copy = cudaMemcpyAsync_fn;
    static size_t copied_bytes = 0;
    cudaMemcpyAsync_fn = [](void*, const void*, size_t bytes, cudaMemcpyKind, cudaStream_t) {
        copied_bytes += bytes;
        return cudaSuccess;
    };
    allow_first = true;
    submissions = 0;
    Loader loader({"unused"}, 0, 0, {0}, 0, capacity, 2 * capacity + 16, capacity, chunk / 4, 2,
                  Backend::MMAP, {{0, 0, capacity, {0}}});
    try {
        loader.next();
        assert(false);
    } catch (const std::runtime_error &error) {
        assert(std::string(error.what()).find("injected registration error") != std::string::npos);
    }
    try { loader.close(); } catch (const std::runtime_error&) {}
    assert(copied_bytes == chunk);
    cudaMemcpyAsync_fn = original_copy;
    assert(registrations == 2 && releases == 1);
    // The same tail failure during open must release the pinned prefix.
    setenv("INSTANTTENSOR_EXP_HOST_REGISTER_ON_OPEN", "1", 1);
    eager_host = true;
    registrations = releases = 0;
    try {
        Loader eager({"unused"}, 0, 0, {0}, 0, capacity, 64, 16, 4096, 2, Backend::MMAP, {});
        assert(false);
    } catch (const std::runtime_error &error) {
        assert(string(error.what()).find("injected registration error") != string::npos);
    }
    assert(registrations == 2 && releases == 1);
    unsetenv("INSTANTTENSOR_EXP_HOST_REGISTER_ON_OPEN");
    unsetenv("INSTANTTENSOR_CACHE_BUFFER");
    cudaHostRegister_fn = original_register;
    cudaHostUnregister_fn = original_unregister;
    cudaGetErrorString_fn = original_error_string;
}

int main() {
    test_channel_blocks<1>();
    test_channel_blocks<3>();
    test_channel_blocks<4>();
    test_channel_partial_drain();
    unsetenv("INSTANTTENSOR_EXP_HOST_REGISTER_ON_OPEN");
    unsetenv("INSTANTTENSOR_EXP_WINDOW_REGISTER_ON_OPEN");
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
        Loader loader({"unused"}, 0, 0, {0}, 0, 16384, 24592, 12288, 4096, 2, Backend::MMAP,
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
    test_fewest_pending_chunks_first();
    test_tensor_submission_limit();
    static int splits = 0, destroys = 0, comm_aborts = 0;
    ncclCommSplit_fn = [](ncclComm_t parent, int color, int key, ncclComm_t *child, ncclConfig_t *config) {
        assert(parent == reinterpret_cast<void*>(1) && color == 0 && key == 1 && !config);
        *child = reinterpret_cast<void*>(2);
        ++splits;
        return ncclSuccess;
    };
    ncclCommDestroy_fn = [](ncclComm_t child) {
        assert(child == reinterpret_cast<void*>(2));
        ++destroys;
        return ncclSuccess;
    };
    ncclCommAbort_fn = [](ncclComm_t child) {
        assert(child == reinterpret_cast<void*>(2));
        ++comm_aborts;
        return ncclSuccess;
    };
    assert(has_comm_split_api());
    auto check_missing_api = [](auto &symbol) {
        const auto saved = symbol;
        symbol = nullptr;
        assert(!has_comm_split_api());
        test_staging_claims();
        assert(!splits && !destroys && !comm_aborts);
        symbol = saved;
    };
    check_missing_api(ncclCommSplit_fn);
    check_missing_api(ncclCommDestroy_fn);
    check_missing_api(ncclCommAbort_fn);
    test_staging_claims();
    test_demand_host_registration();
    inject_error = true;
    Loader loader({"unused"}, 0, 0, {0}, 0, 16384, 24592, 12288, 4096, 2, Backend::MMAP,
                  {{0,0,12288,{0}}});
    bool caught = false;
    try { loader.next(); } catch (const std::runtime_error &e) {
        caught = std::string(e.what()).find("injected") != std::string::npos;
    }
    assert(caught);
    try { loader.close(); } catch (const std::runtime_error&) {}
    assert(aborts > 0 && active == 0);
    test_pipelined_receives();
    test_release_after_close_reclaims_slot();
    assert(splits == 4 && destroys == splits && !comm_aborts);
    test_failure_during_transfer_poll();
    assert(splits == 5 && destroys == 4 && comm_aborts == 1);
    ncclCommSplit_fn = nullptr;
    test_one_sided_forwarding();
    test_one_sided_preflight();
    test_failed_rma_teardown(true);
    test_failed_rma_teardown(false);
    test_one_sided_startup();
    test_tcp_buffer_init_failure();
    test_native_tcp_abort(false);
    test_native_tcp_abort(true);
}
