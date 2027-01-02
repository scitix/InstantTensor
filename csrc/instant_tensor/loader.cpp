#include <instant_tensor/loader.hpp>
#include <instant_tensor/tracing/gpu_recorder.hpp>
#include <deque>
#include <set>

namespace instanttensor {

void HostBufferCacheEntry::register_next_chunk(tracing::Recorder *recorder) {
    // Keep registration boundaries stable even when a smaller loader reuses this allocation.
    size_t bytes = std::min(CUDA_HOST_REGISTRATION_CHUNK_SIZE, this->size - this->registered_bytes);
    const auto start = recorder ? tracing::now() : 0;
    CUDA_CHECK(cudaHostRegister((char*)this->ptr + this->registered_bytes, bytes, 0));
    if (recorder) recorder->host_register.span("host_register", -1, start, tracing::now(), this->registered_bytes, bytes);
    this->registered_bytes += bytes;
}

void HostBufferCacheEntry::release() {
    while (this->registered_bytes) {
        size_t offset = ROUND_DOWN(this->registered_bytes - 1, CUDA_HOST_REGISTRATION_CHUNK_SIZE);
        CUDA_CHECK(cudaHostUnregister((char*)this->ptr + offset));
        this->registered_bytes = offset;
    }
    free(this->ptr);
    this->ptr = nullptr;
}

namespace {

class HostBufferCache {// NOTE: do not cache too many entries since get() is O(n)
    std::mutex mutex;
    vector<HostBufferCacheEntry> cached_host_buffers;
public:
    ~HostBufferCache() {
        std::lock_guard<std::mutex> lock(this->mutex);
        for(auto& entry : this->cached_host_buffers) {
            entry.release();
        }
    }
    void put(HostBufferCacheEntry entry) {
        std::lock_guard<std::mutex> lock(this->mutex);
        this->cached_host_buffers.emplace_back(std::move(entry));
    }
    HostBufferCacheEntry get(size_t size) {
        std::lock_guard<std::mutex> lock(this->mutex);
        for(size_t i = 0; i < this->cached_host_buffers.size(); i++) {
            if (this->cached_host_buffers[i].size >= size) {
                HostBufferCacheEntry entry = std::move(this->cached_host_buffers[i]);
                this->cached_host_buffers.erase(this->cached_host_buffers.begin() + i);
                return entry;
            }
        }
        return {};
    }
};

auto host_buffer_cache = std::make_unique<HostBufferCache>();

} // namespace

void cleanup() {
    cleanup_io_backends();
    host_buffer_cache.reset();
}

namespace {

void* aligned_pointer(void* pointer, size_t alignment) {
    return reinterpret_cast<void*>(ROUND_UP(reinterpret_cast<uintptr_t>(pointer), alignment));
}

// Event completion, not CPU submission, authorizes returning a buffer to its allocator.
class GPUStream {
public:
    cudaStream_t stream = nullptr;
    GPUStream() { CUDA_CHECK(cudaStreamCreateWithFlags(&this->stream, cudaStreamNonBlocking)); }
    ~GPUStream() { if (this->stream) cudaStreamDestroy(this->stream); }
};
class GPUEvent {
public:
    cudaEvent_t event = nullptr;
    GPUEvent() { CUDA_CHECK(cudaEventCreateWithFlags(&this->event, cudaEventDisableTiming)); }
    ~GPUEvent() { if (this->event) cudaEventDestroy_fn(this->event); }
    bool is_complete() const {
        auto result = cudaEventQuery(this->event);
        if (cudaErrorIsNotReady(result)) return false;
        CUDA_CHECK(result);
        return true;
    }
};
}

string nccl_one_sided_unavailable_reason(size_t communicator) {
    if (!communicator || !nccl_binding::init())
        throw std::invalid_argument("distributed loading requires a NCCL communicator");
    if (!nccl_binding::has_host_rma_api())
        return "NCCL_ONE_SIDED requires NCCL host RMA APIs (NCCL 2.29.7 or newer)";
    int runtime_version;
    NCCL_CHECK(ncclGetVersion(&runtime_version));
    if (runtime_version < ncclCommProperties_t::abi_version)
        return "NCCL_ONE_SIDED requires NCCL 2.29.7 or newer to query host RMA support "
               "(loaded version code " + std::to_string(runtime_version) + ")";
    ncclCommProperties_t properties{};
    NCCL_CHECK(ncclCommQueryProperties(reinterpret_cast<ncclComm_t>(communicator), &properties));
    if (!properties.hostRmaSupport)
        return "NCCL_ONE_SIDED requires host RMA support on this communicator";
    return {};
}

Loader::Loader(const vector<string>& filenames, int device, int rank, vector<int> node_id_by_rank,
    size_t communicator, size_t staging_size, size_t device_buffer_size, size_t aligned_max_fused_tensor_size,
    size_t chunk_size, size_t io_depth, int backend,
    vector<FusedTensor> fused_tensors, bool trace_enabled, TransferBackend transfer_backend,
    TransferPolicy transfer_policy, TCPBootstrap tcp, bool enable_comm_split)
    : fused_tensors(std::move(fused_tensors)), rank(rank), world_size(node_id_by_rank.size()),
      node_id_by_rank(std::move(node_id_by_rank)),
      communicators{reinterpret_cast<ncclComm_t>(communicator)}, transfer_backend(transfer_backend),
      transfer_policy(transfer_policy),
      device_buffer_size(device_buffer_size), aligned_max_fused_tensor_size(aligned_max_fused_tensor_size),
      control_send_queue(this->world_size > 1) {
    if (!cuda_binding::init()) throw std::runtime_error("CUDA runtime not loaded");
    if (this->world_size > 1 && (!this->communicators.front() || !nccl_binding::init()))
        throw std::invalid_argument("distributed loading requires a NCCL communicator");
    if (tcp.listener_fd >= 0 && (tcp.endpoints.size() != size_t(this->world_size) || !tcp.abort))
        throw std::invalid_argument("Incomplete TCP bootstrap");
    if (transfer_backend != TransferBackend::NCCL_TWO_SIDED && transfer_backend != TransferBackend::NCCL_ONE_SIDED)
        throw std::invalid_argument("invalid transfer backend");
    if (this->one_sided() && !nccl_binding::has_host_rma_api())
        throw std::runtime_error("NCCL_ONE_SIDED requires NCCL host RMA APIs");
    if (this->rank < 0 || this->rank >= this->world_size || !io_depth || io_depth > MAX_IO_DEPTH ||
        !chunk_size || chunk_size > MAX_CHUNK_SIZE || chunk_size % PAGE_SIZE ||
        !this->aligned_max_fused_tensor_size || this->aligned_max_fused_tensor_size % MAX_TENSOR_ALIGNMENT)
        throw std::invalid_argument("invalid tensor pipeline configuration");
    for (int node_id : this->node_id_by_rank)
        if (node_id < 0 || node_id >= this->world_size)
            throw std::invalid_argument("invalid node ID");
    if (!staging_size || staging_size % PAGE_SIZE)
        throw std::invalid_argument("staging_size must be positive and page aligned");
    const int reserved_device_buffer_count = reserved_buffer_count(this->transfer_policy);
    if (this->device_buffer_size < MAX_TENSOR_ALIGNMENT || this->device_buffer_size % MAX_TENSOR_ALIGNMENT ||
        this->aligned_max_fused_tensor_size > (this->device_buffer_size - MAX_TENSOR_ALIGNMENT) / reserved_device_buffer_count)
        throw std::invalid_argument("device_buffer_size must fit all reserved regions and at least one shared alignment unit");
    for (size_t fused_id = 0; fused_id < this->fused_tensors.size(); ++fused_id) {
        auto &tensor = this->fused_tensors[fused_id];
        tensor.first_tensor_id = this->fused_id_by_tensor_id.size();
        this->fused_id_by_tensor_id.insert(this->fused_id_by_tensor_id.end(), tensor.tensor_count(), fused_id);
        if (tensor.file_index >= filenames.size())
            throw std::invalid_argument("invalid tensor file index");
        const auto &target_ranks = tensor.target_ranks;
        if (!std::is_sorted(target_ranks.begin(), target_ranks.end()) ||
            std::adjacent_find(target_ranks.begin(), target_ranks.end()) != target_ranks.end())
            throw std::invalid_argument("tensor target ranks must be sorted and unique");
        for (int peer_rank : target_ranks) if (peer_rank < 0 || peer_rank >= this->world_size)
            throw std::invalid_argument("invalid tensor target rank");
        if (!target_ranks.empty() && (tensor.size > this->aligned_max_fused_tensor_size ||
                                     tensor.staging_bytes() > staging_size))
            throw std::invalid_argument("buffer cannot hold largest tensor");
    }
    auto &context = this->io_context;
    context.device_idx = device;
    context.backend = static_cast<Backend>(backend);
    context.chunk_size = chunk_size;
    context.io_depth = io_depth;
    context.staging_size = staging_size;
    context.chunks.resize(io_depth);
    if (trace_enabled) {
        this->recorder = std::make_unique<tracing::Recorder>(io_depth);
        context.read_timings = this->recorder->read_timings.data();
    }
    for (const auto &filename : filenames) context.file_info.push_back({filename, -1, 0});
    try {
        this->init_communicators(enable_comm_split);
        context.io_backend = make_io_backend(context.backend, context);
        this->uses_host_staging = context.io_backend->needs_host_buffer();
        this->open_files();
        this->init_tcp(std::move(tcp));
        this->init_buffer();
        this->init_threads();
    } catch (...) {
        this->record_error(std::current_exception());
        // Buffer setup can fail before the coordinator can notify TCP.
        if (this->tcp_thread.joinable() && !this->coordinator_thread.joinable())
            this->finish_control();
        this->close();
        throw;
    }
}

void Loader::init_communicators(bool enable_comm_split) {
    if (this->world_size == 1 || this->one_sided()) return;
    if (!enable_comm_split || !nccl_binding::has_comm_split_api()) {
        fprintf(stderr, "[InstantTensor][WARNING] NCCL communicator split APIs are unavailable on at least "
                        "one rank. Using a single communicator, which may reduce transfer performance.\n");
        return;
    }
    // Split collectively before rank-local file setup can fail. One color
    // and the parent rank as key preserve membership and subgroup ordering.
    this->communicators.reserve(TWO_SIDED_COMM_COUNT);
    while (this->communicators.size() < TWO_SIDED_COMM_COUNT) {
        ncclComm_t child = nullptr;
        NCCL_CHECK(ncclCommSplit(this->communicators.front(), 0, this->rank, &child, nullptr));
        this->communicators.push_back(child);
        ++this->num_split_communicators;
    }
}

void Loader::destroy_communicators() {
    // Called by TCP on failure, or by close after joining TCP. The transfer
    // thread may still be unwinding, so leave its handle array unchanged.
    while (this->num_split_communicators) {
        auto child = this->communicators[this->num_split_communicators--];
        try {
            if (this->pipeline_failed) NCCL_CHECK(ncclCommAbort(child));
            else NCCL_CHECK(ncclCommDestroy(child));
        } catch (const std::exception &error) {
            // Still abort the parent and finish local cleanup.
            this->communicator_error = error.what();
        }
    }
}

void Loader::open_files() {
    this->files_open = true; // Also close partially opened files on failure.
    this->io_context.io_backend->open_files();
    for (const auto &tensor : this->fused_tensors) {
        const auto &file = this->io_context.file_info[tensor.file_index];
        if (tensor.file_offset + tensor.size > static_cast<size_t>(file.size))
            throw std::runtime_error("Tensor extends beyond end of file");
    }
}

void Loader::close_files() {
    if (!this->files_open) return;
    this->io_context.io_backend->close_files();
    this->files_open = false;
}

void Loader::init_tcp(TCPBootstrap tcp) {
    // Let TCP handle peer failures during allocation and blocking NCCL setup.
    if (tcp.listener_fd >= 0)
        this->tcp_thread = std::thread(&Loader::run_tcp, this, std::move(tcp));
}

void Loader::init_buffer() {
    auto &context = this->io_context;
    if (this->one_sided()) NCCL_CHECK(ncclMemAlloc(&this->device_allocation, this->device_buffer_size));
    else CUDA_CHECK(cudaMalloc(&this->device_allocation, this->device_buffer_size));
    this->final_device_buffer = this->device_allocation;
    if (this->uses_host_staging) {
        auto &buffer = context.host_staging_buffer_entry;
        buffer = host_buffer_cache->get(context.staging_size);
        if (!buffer.ptr) {
            if (posix_memalign(&buffer.ptr, PAGE_SIZE, context.staging_size)) throw std::bad_alloc();
            buffer.size = context.staging_size;
        }
    } else {
        CUDA_CHECK(cudaMalloc(&this->device_staging_allocation, context.staging_size + PAGE_SIZE - 1));
        context.aligned_device_staging_buffer = aligned_pointer(this->device_staging_allocation, PAGE_SIZE);
    }
    context.io_backend->init_buffer();
    this->backend_buffer_initialized = true;
    if (this->uses_host_staging && _env_exp_host_register_on_open()) {
        auto &buffer = context.host_staging_buffer_entry;
        while (buffer.registered_bytes < context.staging_size)
            buffer.register_next_chunk(this->recorder.get());
    }
    if (this->one_sided() && _env_exp_window_register_on_open()) {
        this->check_error();
        GPUStream stream;
        GPUEvent initialized;
        this->register_transfer_window(stream.stream, initialized.event);
        this->check_error();
    }
}

void Loader::register_transfer_window(cudaStream_t stream, cudaEvent_t initialized) {
    // NCCL_WIN_COLL_SYMMETRIC describes the registered pool. Source and
    // destination offsets within it can differ. Without a symmetric source
    // window ncclPutSignal returns ncclInvalidArgument (NCCL 2.29).
    const auto start = this->recorder ? tracing::now() : 0;
    NCCL_CHECK(ncclCommWindowRegister(this->communicators.front(), this->final_device_buffer,
        this->device_buffer_size, &this->transfer_window, NCCL_WIN_COLL_SYMMETRIC));
    if (this->recorder)
        this->recorder->window_register.span("window_register", -1, start, tracing::now(), 0, this->device_buffer_size);
    // NCCL may report success with a null window on unsupported communicators.
    if (!this->transfer_window)
        throw std::runtime_error("NCCL_ONE_SIDED requires symmetric windows and host RMA support on this communicator");
    // NCCL 2.29 lazily registers its internal signal window collectively
    // on the first RMA operation. Even ranks without transfers must enter it.
    // Signal and consume our own slot on one stream, leaving peer FIFOs untouched.
    // A remote failure can trigger abort while a setup call is blocked.
    if (this->pipeline_failed) return;
    NCCL_CHECK(ncclSignal(this->rank, this->communicators.front(), stream));
    if (this->pipeline_failed) return;
    NCCL_CHECK(ncclWaitSignal(this->rank, this->communicators.front(), stream));
    CUDA_CHECK(cudaEventRecord(initialized, stream));
    CUDA_CHECK(cudaEventSynchronize(initialized));
    this->transfer_window_ready = true;
}

void Loader::init_threads() {
    this->io_context.io_backend->init_threads();
    this->storage_io_thread = this->start_worker_thread(&Loader::run_storage_io, false);
    this->staging_to_device_copy_thread = this->start_worker_thread(&Loader::run_staging_to_device_copy, true);
    this->device_manager_thread = this->start_worker_thread(&Loader::run_device_manager, false);
    this->coordinator_thread = this->start_worker_thread(&Loader::run_coordinator, false);
    if (this->world_size > 1)
        this->p2p_transfer_thread = this->start_worker_thread(&Loader::run_p2p_transfer, true);
}

void Loader::destroy_threads() {
    // The coordinator sends the terminal control record. TCP must finish
    // any communicator abort before we join P2P and reclaim registered memory.
    if (this->coordinator_thread.joinable()) this->coordinator_thread.join();
    if (this->tcp_thread.joinable()) this->tcp_thread.join();
    this->worker_stop_requested = true;
    for (auto *thread : {&this->storage_io_thread, &this->device_manager_thread,
                         &this->staging_to_device_copy_thread, &this->p2p_transfer_thread})
        if (thread->joinable()) thread->join();
    if (this->io_context.io_backend) this->io_context.io_backend->destroy_threads();
}

Loader::~Loader() {
    try { this->close(); } catch (...) {}
}

std::thread Loader::start_worker_thread(void (Loader::*body)(), bool uses_cuda) {
    return std::thread([this, body, uses_cuda]() {
        try {
            if (uses_cuda) CUDA_CHECK(cudaSetDevice(this->io_context.device_idx));
            (this->*body)();
        } catch (...) {
            this->record_error(std::current_exception());
            if (body == &Loader::run_coordinator) this->finish_control();
        }
    });
}

void Loader::record_error(std::exception_ptr error) {
    std::lock_guard<std::mutex> guard(this->pipeline_error_mutex);
    if (!this->pipeline_error) this->pipeline_error = error;
    this->pipeline_failed.store(true);
}
void Loader::fail(const string& message) {
    this->record_error(std::make_exception_ptr(std::runtime_error(message)));
}
void Loader::check_error() {
    if (!this->pipeline_failed.load()) return;
    std::lock_guard<std::mutex> guard(this->pipeline_error_mutex);
    std::rethrow_exception(this->pipeline_error);
}
UserReadyTensor Loader::next() {
    UserReadyTensor ready_tensor;
    for (;;) {
        this->check_error();
        if (this->user_ready_tensors.pop(ready_tensor)) return ready_tensor;
        if (this->distributed_loading_finished || this->user_close_requested) {
            // A worker can fail and finish the coordinator after the first check.
            this->check_error();
            throw std::runtime_error("No more tensors");
        }
        std::this_thread::yield();
    }
}
void Loader::release(size_t tensor_id) { this->user_released_tensors.push(tensor_id); }
void Loader::finish_control() {
    if (this->world_size > 1)
        this->control_send_queue.push({-1, {this->pipeline_failed ? FAILED : SHUTDOWN, 0, this->rank}});
    this->distributed_loading_finished = true;
}

void Loader::run_tcp(TCPBootstrap tcp) {
    // Local failure, peer failure and a disconnect can all report the same
    // fault. Only this thread calls the borrowed backend's abort callback.
    auto abort_once = [&]() {
        if (this->aborted || !this->communicator_error.empty()) return;
        this->destroy_communicators();
        try {
            tcp.abort();
            this->aborted = true;
        } catch (const std::exception &error) {
            this->communicator_error = string("NCCL communicator abort failed: ") + error.what();
        }
    };
    auto on_failure = [&](int failed_rank) {
        if (!this->pipeline_failed)
            this->fail("Distributed tensor loading failed on rank " + std::to_string(failed_rank));
        // A blocking NCCL call may need abort to return.
        abort_once();
    };
    try {
        size_t max_claim_count = std::min(this->fused_tensors.size(), this->io_context.staging_size / PAGE_SIZE);
        TCPTransport transport(this->rank, tcp.listener_fd, tcp.magic, tcp.endpoints,
                               this->recorder ? &this->recorder->control : nullptr, max_claim_count);
        this->tcp_peers = transport.run(this->control_send_queue, this->control_recv_queue,
                                        on_failure, this->tensor_claim_rank());
    } catch (const std::exception &error) {
        this->fail(string("TCP control transport failed: ") + error.what());
        abort_once();
    }
}

unique_ptr<tracing::Recorder> Loader::take_trace() {
    if (!this->cleaned || !this->recorder) throw std::logic_error("no closed trace available");
    this->io_context.read_timings = nullptr;
    return std::move(this->recorder);
}

void Loader::close() {
    this->request_close();
    if (!this->cleaned) {
        this->destroy_threads();
        // A failure before TCP startup also needs to release the split communicators.
        this->destroy_communicators();
        // The TCP worker has joined and no transfer thread can still read
        // this handle. A completed abort has torn down the registration.
        if (this->aborted) this->transfer_window = nullptr;
        this->destroy_buffer();
        this->close_files();
        this->cleaned = true;
        if (_env_debug()) {
            auto io_depths = this->io_statistics.averages();
            auto device_depths = this->cuda_statistics.averages();
            debug_log("Average queue depth: IO=%.3f, IO_READY=%.3f, CUDA=%.3f",
                      io_depths[0], device_depths[0], device_depths[1]);
        }
    }
    if (!this->communicator_error.empty()) throw std::runtime_error(this->communicator_error);
    this->check_error();
}

void Loader::destroy_buffer() {
    auto &context = this->io_context;
    if (this->backend_buffer_initialized) {
        context.io_backend->destroy_buffer();
        this->backend_buffer_initialized = false;
    }
    auto &buffer = context.host_staging_buffer_entry;
    if (buffer.ptr) {
        if (_env_cache_buffer() && !this->pipeline_failed) host_buffer_cache->put(std::move(buffer));
        else buffer.release();
        buffer = {};
    }
    if (this->device_staging_allocation) {
        CUDA_CHECK(cudaFree(this->device_staging_allocation));
        this->device_staging_allocation = nullptr;
    }
    if (this->device_allocation) {
        if (this->one_sided()) {
            if (this->transfer_window) {
                // If abort failed, the window may still be targeted by a peer.
                // Retain the allocation rather than freeing live RMA memory.
                if (this->pipeline_failed) return;
                NCCL_CHECK(ncclCommWindowDeregister(this->communicators.front(), this->transfer_window));
                this->transfer_window = nullptr;
            }
            NCCL_CHECK(ncclMemFree(this->device_allocation));
        } else CUDA_CHECK(cudaFree(this->device_allocation));
        this->device_allocation = nullptr;
    }
}

void Loader::run_storage_io() {
    struct IOReadState {
        size_t aligned_staging_offset, padded_read_size;
        size_t submitted_read_bytes = 0, pending_chunk_count = 0;
    };
    auto &context = this->io_context;
    BufferAllocator staging_allocator(context.staging_size, PAGE_SIZE);
    using IOReadStates = std::map<size_t, IOReadState>;
    IOReadStates io_read_states;
    vector<IOReadStates::iterator> submitting_fused_tensors;
    submitting_fused_tensors.reserve(MAX_SUBMITTING_FUSED_TENSORS);
    vector<int64_t> claim_batch;
    size_t next_claim_index = 0;
    bool claims_exhausted = false;
    auto request_batch = [&]() {
        this->io_to_coordinator_claim_requests.push(staging_allocator.available_bytes());
    };
    vector<int> free_slot_ids;
    vector<size_t> tensor_id_by_slot_id(context.io_depth);
    std::deque<int> slot_ids_to_retry;
    for (int slot_id = static_cast<int>(context.io_depth) - 1; slot_id >= 0; --slot_id)
        free_slot_ids.push_back(slot_id);
    auto publish_io_completion = [&](size_t tensor_id, size_t aligned_staging_offset) {
        size_t logical_staging_offset = aligned_staging_offset + this->fused_tensors[tensor_id].file_offset % PAGE_SIZE;
        this->io_completion_queue.push({tensor_id, logical_staging_offset, 0});
    };
    auto allocate_next_fused_tensor = [&]() {
        if (next_claim_index == claim_batch.size()) {
            if (!this->coordinator_to_io_claim_batches.pop(claim_batch)) return io_read_states.end();
            next_claim_index = 0;
            if (claim_batch.empty()) {
                claims_exhausted = true;
                return io_read_states.end();
            }
        }
        size_t tensor_id = claim_batch[next_claim_index];
        size_t padded_read_size = this->fused_tensors[tensor_id].padded_read_size();
        // Leave the batch head in place until a contiguous range is available.
        auto aligned_staging_offset = staging_allocator.allocate(padded_read_size);
        if (!aligned_staging_offset) return io_read_states.end();
        if (this->recorder) this->recorder->io.mark("stage", tensor_id, *aligned_staging_offset, padded_read_size);
        auto state = io_read_states.emplace(tensor_id, IOReadState{*aligned_staging_offset, padded_read_size}).first;
        // Overlap the next claim with reads for the last fused tensor in this batch.
        if (++next_claim_index == claim_batch.size()) request_batch();
        return state;
    };
    auto prepare_read_slot = [&](auto selected) {
        auto &[tensor_id, io_read_state] = **selected;
        const auto &tensor = this->fused_tensors[tensor_id];
        int slot_id = free_slot_ids.back();
        free_slot_ids.pop_back();
        size_t aligned_file_offset = ROUND_DOWN(tensor.file_offset, PAGE_SIZE) + io_read_state.submitted_read_bytes;
        size_t aligned_chunk_size = next_read_size(
            io_read_state.padded_read_size - io_read_state.submitted_read_bytes, context.chunk_size);
        size_t file_size = static_cast<size_t>(context.file_info[tensor.file_index].size);
        size_t logical_chunk_size = std::min(aligned_chunk_size, file_size - aligned_file_offset);
        context.chunks[slot_id] = Chunk{
            .aligned_size = aligned_chunk_size,
            .logical_size = logical_chunk_size,
            .file_index = tensor.file_index,
            .file_offset = aligned_file_offset,
            .staging_buffer_offset = io_read_state.aligned_staging_offset + io_read_state.submitted_read_bytes,
        };
        if (this->recorder) this->recorder->read_timings[slot_id] = {tracing::now()};
        tensor_id_by_slot_id[slot_id] = tensor_id;
        io_read_state.submitted_read_bytes += aligned_chunk_size;
        ++io_read_state.pending_chunk_count;
        // Only the submission position is freed here. The read state survives
        // pending chunks, retries and the subsequent staging copy.
        if (io_read_state.submitted_read_bytes == io_read_state.padded_read_size)
            submitting_fused_tensors.erase(selected);
        return slot_id;
    };
    auto finish_slot = [&](int slot_id) {
        size_t tensor_id = tensor_id_by_slot_id[slot_id];
        auto &io_read_state = io_read_states.at(tensor_id);
        if (this->recorder) {
            const auto &read_timing = this->recorder->read_timings[slot_id];
            const auto &chunk = context.chunks[slot_id];
            this->recorder->io.span("read", tensor_id, read_timing.submitted, tracing::now(),
                                  chunk.file_offset, chunk.logical_size);
            if (read_timing.finished)
                this->recorder->io.span("worker", tensor_id, read_timing.started, read_timing.finished, chunk.file_offset);
        }
        --io_read_state.pending_chunk_count;
        free_slot_ids.push_back(slot_id);
        if (!io_read_state.pending_chunk_count && io_read_state.submitted_read_bytes == io_read_state.padded_read_size) {
            publish_io_completion(tensor_id, io_read_state.aligned_staging_offset);
        }
    };
    try {
        request_batch();
        while (!this->worker_stop_requested && !this->pipeline_failed) {
            bool made_progress = false;
            size_t tensor_id;
            while (this->staging_released_io_buffers.pop(tensor_id)) {
                auto io_read_state = io_read_states.at(tensor_id);
                staging_allocator.release(io_read_state.aligned_staging_offset);
                if (this->recorder) this->recorder->io.mark("stage_free", tensor_id);
                io_read_states.erase(tensor_id);
                made_progress = true;
            }
            std::optional<int> slot_id;
            if (!slot_ids_to_retry.empty()) {
                slot_id = slot_ids_to_retry.front();
                slot_ids_to_retry.pop_front();
            } else if (!free_slot_ids.empty()) {
                // Claim order breaks ties. A new fused tensor starts with zero outstanding
                // reads, so reserve staging only if it would win this slot.
                auto selected = std::min_element(submitting_fused_tensors.begin(), submitting_fused_tensors.end(),
                    [](auto a, auto b) { return a->second.pending_chunk_count < b->second.pending_chunk_count; });
                if (!claims_exhausted && submitting_fused_tensors.size() < MAX_SUBMITTING_FUSED_TENSORS &&
                    (selected == submitting_fused_tensors.end() || (*selected)->second.pending_chunk_count > 0)) {
                    auto next = allocate_next_fused_tensor();
                    if (next != io_read_states.end()) {
                        made_progress = true;
                        if (next->second.padded_read_size)
                            selected = submitting_fused_tensors.insert(submitting_fused_tensors.end(), next);
                        else publish_io_completion(next->first, next->second.aligned_staging_offset);
                    }
                }
                if (selected != submitting_fused_tensors.end()) slot_id = prepare_read_slot(selected);
            }
            if (slot_id) {
                auto result = context.io_backend->start_read_chunk(*slot_id);
                if (result == IOSubmitStatus::Retry) slot_ids_to_retry.push_front(*slot_id);
                else if (result == IOSubmitStatus::Completed) finish_slot(*slot_id);
                made_progress = true;
            }
            // Poll after every submission: io_submit/io_uring_submit can block.
            vector<IOCompletion> completions;
            context.io_backend->poll(completions);
            for (auto &completion : completions) {
                if (completion.error) std::rethrow_exception(completion.error);
                if (completion.retry) slot_ids_to_retry.push_back(completion.slot_id);
                else finish_slot(completion.slot_id);
                made_progress = true;
            }
            if (_env_debug()) this->io_statistics.observe({context.io_depth - free_slot_ids.size()});
            if (claims_exhausted && io_read_states.empty()) {
                this->storage_io_drained = true;
                return;
            }
            if (!made_progress) std::this_thread::yield();
        }
        context.io_backend->abort();
    } catch (...) {
        auto error = std::current_exception();
        context.io_backend->abort();
        std::rethrow_exception(error);
    }
}

void Loader::run_staging_to_device_copy() {
    GPUStream copy_stream;
    unique_ptr<tracing::GPURecorder> gpu_recorder;
    if (this->recorder) gpu_recorder = std::make_unique<tracing::GPURecorder>(
        this->recorder->copy, copy_stream.stream, STAGING_COPY_DEPTH);
    std::array<GPUEvent, STAGING_COPY_DEPTH> copy_events;
    struct CopySliceCompletion { size_t event_slot; bool is_final_slice; StagingCopyTask copy_task; };
    std::deque<CopySliceCompletion> in_flight_copy_slices;
    std::optional<StagingCopyTask> active_copy;
    auto &host_buffer = this->io_context.host_staging_buffer_entry;
    void *staging_base = this->uses_host_staging ? host_buffer.ptr : this->io_context.aligned_device_staging_buffer;
    size_t slice_staging_offset = 0, submitted_copy_bytes = 0, next_event_index = 0;
    while (!this->worker_stop_requested && !this->pipeline_failed) {
        bool made_progress = false;
        if (!in_flight_copy_slices.empty() && copy_events[in_flight_copy_slices.front().event_slot].is_complete()) {
            auto copy_slice = in_flight_copy_slices.front();
            in_flight_copy_slices.pop_front();
            if (gpu_recorder) gpu_recorder->complete(copy_slice.event_slot);
            if (copy_slice.is_final_slice) {
                this->staging_released_io_buffers.push(copy_slice.copy_task.tensor_id);
                this->S2D_completion_queue.push(copy_slice.copy_task);
            }
            made_progress = true;
        }
        StagingCopyTask queued_copy;
        if (!active_copy && this->S2D_submission_queue.pop(queued_copy)) {
            active_copy = queued_copy;
            slice_staging_offset = queued_copy.logical_staging_offset;
            submitted_copy_bytes = 0;
        }
        if (active_copy && in_flight_copy_slices.size() < STAGING_COPY_DEPTH) {
            const auto &tensor = this->fused_tensors[active_copy->tensor_id];
            size_t copy_size = std::min(STAGING_COPY_SLICE_SIZE, tensor.size - submitted_copy_bytes);
            if (this->uses_host_staging) {
                // Extend the pinned prefix only when the next H2D slice needs it.
                if (copy_size && slice_staging_offset >= host_buffer.registered_bytes) {
                    if (in_flight_copy_slices.empty()) host_buffer.register_next_chunk(this->recorder.get());
                    else if (!made_progress) std::this_thread::yield();
                    continue;
                }
                // One H2D operation must stay within a single cudaHostRegister range,
                // even when both adjacent ranges are already registered.
                size_t chunk_size = CUDA_HOST_REGISTRATION_CHUNK_SIZE;
                copy_size = std::min(copy_size, chunk_size - slice_staging_offset % chunk_size);
            }
            size_t event_slot = next_event_index++ % STAGING_COPY_DEPTH;
            if (gpu_recorder)
                gpu_recorder->begin(event_slot, active_copy->tensor_id, submitted_copy_bytes, copy_size);
            if (copy_size) CUDA_CHECK(cudaMemcpyAsync(
                (char*)this->final_device_buffer + active_copy->device_offset + submitted_copy_bytes,
                (char*)staging_base + slice_staging_offset,
                copy_size, this->uses_host_staging ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice, copy_stream.stream));
            if (gpu_recorder) gpu_recorder->end(event_slot);
            CUDA_CHECK(cudaEventRecord(copy_events[event_slot].event, copy_stream.stream));
            slice_staging_offset += copy_size;
            submitted_copy_bytes += copy_size;
            bool is_final_slice = submitted_copy_bytes == tensor.size;
            in_flight_copy_slices.push_back({event_slot, is_final_slice, *active_copy});
            if (is_final_slice) active_copy.reset();
            made_progress = true;
        }
        if (!made_progress) std::this_thread::yield();
    }
    // H2D/D2D has no peer dependency; finish submitted copies before pool teardown.
    for (const auto &copy_slice : in_flight_copy_slices) CUDA_CHECK(cudaEventSynchronize(copy_events[copy_slice.event_slot].event));
    if (gpu_recorder) gpu_recorder->finish();
}

void Loader::run_p2p_transfer() {
    struct StreamQueue {
        GPUStream stream;
        struct Slot {
            RankTransferTask task;
            GPUEvent completion;
        };
        size_t submitted = 0, completed = 0;
        vector<Slot> slots;
        std::deque<tracing::GPUOperation> log;
        unique_ptr<tracing::GPURecorder> recorder;

        size_t in_flight() const { return this->submitted - this->completed; }
    };
    const bool one_sided = this->one_sided();
    vector<StreamQueue> queues(one_sided ? 2 : this->communicators.size());
    for (auto &queue : queues) {
        // Any one two-sided communicator may consume the entire shared depth.
        queue.slots.resize(one_sided ? ONE_SIDED_TRANSFER_DEPTH : TWO_SIDED_TRANSFER_DEPTH);
        if (this->recorder)
            queue.recorder = std::make_unique<tracing::GPURecorder>(
                queue.log, queue.stream.stream, queue.slots.size());
    }

    if (one_sided && !this->transfer_window_ready) {
        if (this->pipeline_failed) return;
        this->register_transfer_window(queues.front().stream.stream, queues.front().slots.front().completion.event);
    }

    auto reap = [&](StreamQueue &queue) {
        bool made_progress = false;
        // A slow peer on one stream must not hold up completions on the other.
        while (queue.in_flight()) {
            size_t index = queue.completed % queue.slots.size();
            auto &oldest = queue.slots[index];
            if (!oldest.completion.is_complete()) break;
            if (queue.recorder) queue.recorder->complete(index);
            this->transfer_completion_queue.push(oldest.task);
            ++queue.completed;
            made_progress = true;
        }
        return made_progress;
    };
    auto submit = [&](StreamQueue &queue, const RankTransferTask &task) {
        size_t index = queue.submitted % queue.slots.size();
        auto &slot = queue.slots[index];
        slot.task = task;
        auto comm = this->communicators[task.comm_index];
        auto stream = queue.stream.stream;
        void *source = static_cast<char*>(this->final_device_buffer) + task.device_offset;
        size_t size = this->fused_tensors[task.tensor_id].size;
        if (queue.recorder) queue.recorder->begin(index, task.tensor_id, task.peer_rank, task.operation_id);
        // Failure can arrive during polling or tracing. This check narrows the
        // race with abort but cannot interrupt an NCCL call already in progress.
        if (this->pipeline_failed) return;
        if (one_sided) {
            if (task.is_send) NCCL_CHECK(ncclPutSignal(source, size, task.peer_rank, this->transfer_window,
                                                      task.destination_offset, comm, stream));
            else NCCL_CHECK(ncclWaitSignal(task.peer_rank, comm, stream));
        } else {
            if (task.is_send) NCCL_CHECK(ncclSend(source, size, ncclInt8, task.peer_rank, comm, stream));
            else NCCL_CHECK(ncclRecv(source, size, ncclInt8, task.peer_rank, comm, stream));
        }
        if (queue.recorder) queue.recorder->end(index);
        CUDA_CHECK(cudaEventRecord(slot.completion.event, stream));
        ++queue.submitted;
    };

    int64_t next_local_msn = 0;
    while (!this->worker_stop_requested && !this->pipeline_failed) {
        bool made_progress = false;
        size_t in_flight = 0;
        for (auto &queue : queues) {
            made_progress |= reap(queue);
            in_flight += queue.in_flight();
        }
        RankTransferTask task;
        if (one_sided) {
            // NCCL currently serializes ncclPutSignal and ncclWaitSignal on the
            // same communicator, even across streams. We use separate streams
            // so future NCCL versions can run them concurrently.
            if (queues[0].in_flight() < ONE_SIDED_TRANSFER_DEPTH && this->transfer_send_queue.pop(task)) {
                submit(queues[0], task);
                made_progress = true;
            }
            if (queues[1].in_flight() < ONE_SIDED_TRANSFER_DEPTH && this->transfer_recv_queue.pop(task)) {
                submit(queues[1], task);
                made_progress = true;
            }
        } else if (in_flight < TWO_SIDED_TRANSFER_DEPTH && this->transfer_send_recv_queue.pop(task)) {
            // Preserve one launch order across communicators even when their events complete out of order.
            if (task.operation_id != next_local_msn++) throw std::logic_error("out-of-order NCCL MSN");
            submit(queues[task.comm_index], task);
            made_progress = true;
        }
        if (!made_progress) std::this_thread::yield();
    }
    for (auto &queue : queues) {
        if (!queue.recorder) continue;
        // Calibrate each stream against its own origin before merging logs.
        queue.recorder->finish();
        auto &log = this->recorder->transfer;
        log.insert(log.end(), queue.log.begin(), queue.log.end());
    }
}

void Loader::run_device_manager() {
    struct DeviceTensorState {
        size_t device_offset;
        int pool_index, buffer_phase, origin_rank;
        size_t remaining_user_references = 0;
        // Close can release all user references before the incoming copy finishes.
        int pending_forward_count = -1; // Unknown until delivery, zero once every send completes.
    };
    TransferTopology topology(this->node_id_by_rank, this->transfer_policy);
    const int reserved_device_buffer_count = reserved_buffer_count(this->transfer_policy);
    const int shared_pool_index = reserved_device_buffer_count;
    const size_t region_size = this->aligned_max_fused_tensor_size;
    vector<BufferAllocator> device_pool_allocators;
    device_pool_allocators.reserve(reserved_device_buffer_count + 1);
    for (int phase = 0; phase < reserved_device_buffer_count; ++phase)
        device_pool_allocators.emplace_back(region_size, MAX_TENSOR_ALIGNMENT);
    device_pool_allocators.emplace_back(this->device_buffer_size - reserved_device_buffer_count * region_size, MAX_TENSOR_ALIGNMENT);
    std::map<size_t, DeviceTensorState> device_tensors;
    std::deque<StagingCopyTask> copies_awaiting_device_memory;
    std::deque<ControlMessage> pending_transfer_requests;
    struct PeerState {
        int64_t next_put = 0, next_wait = 0;
        std::map<int64_t, ControlMessage> written;
    };
    vector<PeerState> peers(this->one_sided() ? this->world_size : 0);
    int64_t nccl_one_sided_next_trace_id = 0;
    std::map<int64_t, ControlMessage> transfer_grants_by_msn;
    int64_t next_submission_msn = 0;
    size_t pending_transfer_count = 0;
    size_t delivered_task_count = 0, expected_task_count = 0, pending_staging_copy_count = 0;
    for (const auto &tensor : this->fused_tensors)
        expected_task_count += std::binary_search(tensor.target_ranks.begin(), tensor.target_ranks.end(), this->rank);

    auto try_allocate_device_tensor = [&](size_t tensor_id, int buffer_phase, int origin_rank) {
        if (device_tensors.count(tensor_id)) throw std::logic_error("duplicate tensor allocation");
        // Dependencies increase (phase, logical rank). Sharing another phase's
        // reserved space could introduce a circular allocation wait.
        if (buffer_phase < 0 || buffer_phase >= reserved_device_buffer_count) throw std::logic_error("invalid transfer phase");
        for (int pool_index : {buffer_phase, shared_pool_index}) {
            if (auto aligned_pool_offset = device_pool_allocators[pool_index].allocate(this->fused_tensors[tensor_id].size)) {
                if (this->recorder) this->recorder->device.mark("device", tensor_id, origin_rank, pool_index);
                device_tensors.emplace(tensor_id, DeviceTensorState{
                    pool_index * region_size + *aligned_pool_offset, pool_index, buffer_phase, origin_rank});
                return true;
            }
        }
        return false;
    };
    auto deliver_and_forward_tensor = [&](size_t tensor_id) {
        auto &tensor_state = device_tensors.at(tensor_id);
        ++delivered_task_count;
        const auto &fused = this->fused_tensors[tensor_id];
        if (!this->user_close_requested) {
            auto *ptr = static_cast<char*>(this->final_device_buffer) + tensor_state.device_offset;
            tensor_state.remaining_user_references = fused.tensor_count();
            for (size_t i = 0; i < fused.tensor_count(); ++i) {
                size_t size = fused.member_sizes.empty() ? fused.size : fused.member_sizes[i];
                this->user_ready_tensors.push({fused.first_tensor_id + i, ptr, size});
                ptr += size;
            }
        }
        const auto &target_ranks = fused.target_ranks;
        auto next = topology.destinations(target_ranks, tensor_state.origin_rank, this->rank);
        tensor_state.pending_forward_count = 0;
        for (int next_rank : {next.remote, next.local}) {
            if (next_rank < 0) continue;
            int buffer_phase = tensor_state.buffer_phase +
                (topology.logical_rank(this->rank) > topology.logical_rank(next_rank));
            ++tensor_state.pending_forward_count;
            ControlMessage request{TRANSFER_REQUEST, static_cast<int64_t>(tensor_id), this->rank, next_rank};
            request.transfer_request = {tensor_state.origin_rank, buffer_phase};
            this->scheduler_to_loader.push({next_rank, request});
        }
    };
    auto release_unused_tensors = [&]() {
        bool made_progress = false;
        // Close supersedes all user releases. Use one snapshot for both the
        // queue and reclamation so an erased ID cannot be looked up next pass.
        const bool closing = this->user_close_requested.load();
        size_t tensor_id;
        while (this->user_released_tensors.pop(tensor_id)) {
            if (!closing) --device_tensors.at(this->fused_id_by_tensor_id.at(tensor_id)).remaining_user_references;
            made_progress = true;
        }
        for (auto it = device_tensors.begin(); it != device_tensors.end();) {
            auto &tensor_state = it->second;
            if ((closing || !tensor_state.remaining_user_references) && tensor_state.pending_forward_count == 0) {
                device_pool_allocators[tensor_state.pool_index].release(
                    tensor_state.device_offset - tensor_state.pool_index * region_size);
                if (this->recorder) this->recorder->device.mark("free", it->first);
                it = device_tensors.erase(it);
                made_progress = true;
            } else ++it;
        }
        return made_progress;
    };
    auto queue_nccl_two_sided = [&](const ControlMessage &message) {
        const auto &msn = message.transfer_msn_grant.msn;
        const int64_t local_msn = this->rank == message.source_rank ? msn.source : msn.destination;
        if (local_msn < next_submission_msn || !transfer_grants_by_msn.emplace(local_msn, message).second)
            throw std::logic_error("duplicate or stale MSN grant");
        // Only a gap in the local MSN sequence delays submission.
        while (!transfer_grants_by_msn.empty() && transfer_grants_by_msn.begin()->first == next_submission_msn) {
            const auto &grant = transfer_grants_by_msn.begin()->second;
            bool is_send = this->rank == grant.source_rank;
            size_t tensor_id = grant.tensor_id;
            const auto &sequence = grant.transfer_msn_grant.msn;
            if (sequence.comm_index < 0 || size_t(sequence.comm_index) >= this->communicators.size())
                throw std::logic_error("invalid communicator in MSN grant");
            if (this->recorder) {
                this->recorder->device.mark(is_send ? "send" : "recv", tensor_id, next_submission_msn,
                                            sequence.global, sequence.comm_index);
            }
            this->transfer_send_recv_queue.push({tensor_id, device_tensors.at(tensor_id).device_offset,
                static_cast<int>(is_send ? grant.destination_rank : grant.source_rank), is_send,
                static_cast<int>(sequence.comm_index), next_submission_msn});
            transfer_grants_by_msn.erase(transfer_grants_by_msn.begin());
            ++next_submission_msn;
            ++pending_transfer_count;
        }
    };
    auto queue_nccl_one_sided = [&](const ControlMessage &message) {
        const bool put = message.kind == TRANSFER_READY;
        int peer = put ? message.destination_rank : message.source_rank;
        auto &state = peers.at(peer);
        auto enqueue = [&](const ControlMessage &notification, int64_t next_transfer_id) {
            size_t id = notification.tensor_id;
            int64_t trace_id = this->recorder ? nccl_one_sided_next_trace_id++ : 0;
            if (this->recorder) this->recorder->device.mark(put ? "put" : "wait", id, trace_id, next_transfer_id);
            auto &queue = put ? this->transfer_send_queue : this->transfer_recv_queue;
            queue.push({id, device_tensors.at(id).device_offset, peer, put, 0, trace_id, next_transfer_id,
                        put ? static_cast<size_t>(notification.transfer_ready.destination_offset) : 0});
            ++pending_transfer_count;
        };

        // Each READY reserves a distinct destination. Number puts in submission order.
        if (put) {
            enqueue(message, state.next_put++);
            return;
        }

        // WaitSignal counts signals from this peer, so only WRITTEN needs reordering.
        const int64_t sequence = message.transfer_written.peer_sequence;
        if (sequence != state.next_wait) {
            if (sequence < state.next_wait || !state.written.emplace(sequence, message).second)
                throw std::logic_error("duplicate or stale WRITTEN notification");
            return;
        }
        enqueue(message, state.next_wait++);
        while (!state.written.empty() && state.written.begin()->first == state.next_wait) {
            enqueue(state.written.begin()->second, state.next_wait++);
            state.written.erase(state.written.begin());
        }
    };
    auto process_transfer_completions = [&]() {
        bool made_progress = false;
        RankTransferTask completed_transfer;
        while (this->transfer_completion_queue.pop(completed_transfer)) {
            if (completed_transfer.is_send) {
                if (this->one_sided()) {
                    // WRITTEN follows CUDA event completion, never just the return
                    // of ncclPutSignal. An earlier WaitSignal can block a future
                    // put on the same communicator and deadlock a cycle of peers.
                    int peer = completed_transfer.peer_rank;
                    ControlMessage written{TRANSFER_WRITTEN, static_cast<int64_t>(completed_transfer.tensor_id),
                                           this->rank, peer};
                    written.transfer_written.peer_sequence = completed_transfer.peer_sequence;
                    this->scheduler_to_loader.push({peer, written});
                }
                --device_tensors.at(completed_transfer.tensor_id).pending_forward_count;
            } else deliver_and_forward_tensor(completed_transfer.tensor_id);
            --pending_transfer_count;
            made_progress = true;
        }
        made_progress |= release_unused_tensors();
        return made_progress;
    };
    auto process_transfer_controls = [&]() {
        bool made_progress = false;
        ControlMessage message;
        while (this->loader_to_device_manager_control.pop(message)) {
            if (message.kind == TRANSFER_REQUEST) {
                pending_transfer_requests.push_back(message);
            } else if (!this->one_sided() && message.kind == TRANSFER_MSN_GRANT) {
                queue_nccl_two_sided(message);
            } else if (this->one_sided() && (message.kind == TRANSFER_READY || message.kind == TRANSFER_WRITTEN)) {
                queue_nccl_one_sided(message);
            } else {
                throw std::logic_error("unexpected CUDA control message");
            }
            made_progress = true;
        }
        return made_progress;
    };
    auto process_pending_transfer_requests = [&]() {
        bool made_progress = false;
        // Try remote requests before local copies, preventing continuous local
        // IO from starving a tensor that already occupies an upstream buffer.
        for (auto it = pending_transfer_requests.begin(); it != pending_transfer_requests.end();) {
            const auto &request = it->transfer_request;
            if (!try_allocate_device_tensor(it->tensor_id, request.buffer_phase, request.origin_rank)) {
                ++it;
                continue;
            }
            if (this->one_sided()) {
                ControlMessage ready{TRANSFER_READY, it->tensor_id, it->source_rank, it->destination_rank};
                ready.transfer_ready.destination_offset = device_tensors.at(it->tensor_id).device_offset;
                this->scheduler_to_loader.push({static_cast<int>(it->source_rank), ready});
            } else {
                // A numbered message already has both buffers reserved and its
                // source data ready. Allocation must never block an MSN window.
                this->scheduler_to_loader.push({this->msn_allocator_rank(),
                    {TRANSFER_MSN_REQUEST, it->tensor_id, it->source_rank, it->destination_rank}});
            }
            it = pending_transfer_requests.erase(it);
            made_progress = true;
        }
        return made_progress;
    };
    // Local delivery can proceed during registration. Do not advertise a
    // destination or report an empty rank drained before the window is ready.
    bool transfers_ready = !this->one_sided();
    auto process_transfers = [&]() {
        bool made_progress = false;
        made_progress |= process_transfer_completions();
        made_progress |= process_transfer_controls();
        if (!transfers_ready) transfers_ready = this->transfer_window_ready.load();
        if (transfers_ready) made_progress |= process_pending_transfer_requests();
        return made_progress;
    };

    while (!this->worker_stop_requested && !this->pipeline_failed) {
        bool made_progress = false;
        // H2D/D2D thread -> scheduler
        StagingCopyTask copy_task;
        while (this->S2D_completion_queue.pop(copy_task)) {
            --pending_staging_copy_count;
            deliver_and_forward_tensor(copy_task.tensor_id);
            made_progress = true;
        }
        made_progress |= process_transfers();

        // IO thread -> scheduler
        while (this->io_completion_queue.pop(copy_task)) copies_awaiting_device_memory.push_back(copy_task);
        // scheduler -> H2D/D2D thread
        for (auto it = copies_awaiting_device_memory.begin(); it != copies_awaiting_device_memory.end();) {
            if (try_allocate_device_tensor(it->tensor_id, 0, this->rank)) {
                it->device_offset = device_tensors.at(it->tensor_id).device_offset;
                this->S2D_submission_queue.push(*it);
                ++pending_staging_copy_count;
                it = copies_awaiting_device_memory.erase(it);
                made_progress = true;
            } else ++it;
        }
        if (_env_debug()) this->cuda_statistics.observe({copies_awaiting_device_memory.size(), pending_staging_copy_count + pending_transfer_count});
        if (transfers_ready && delivered_task_count == expected_task_count && device_tensors.empty()) {
            this->device_tensors_drained = true;
            return;
        }
        if (!made_progress) std::this_thread::yield();
    }
}

void Loader::run_coordinator() {
    const int claim_rank = this->tensor_claim_rank();
    std::unique_ptr<TensorTaskPool> global_tensor_tasks;
    std::unique_ptr<MessageSequencer> transfer_msn_allocator;
    if (this->rank == claim_rank)
        global_tensor_tasks = std::make_unique<TensorTaskPool>(this->fused_tensors, this->world_size);
    if (!this->one_sided() && this->rank == this->msn_allocator_rank())
        transfer_msn_allocator = std::make_unique<MessageSequencer>(this->world_size, this->communicators.size());
    std::deque<ControlMessage> local_control_messages;
    std::set<int> drained_ranks;
    bool reported_rank_drained = false;
    auto trace_control = [&](const char *event, const ControlMessage &message, int recipient) {
        if (message.kind == TENSOR_CLAIM_REQUEST || message.kind == TENSOR_CLAIM_RESPONSE ||
            message.kind == TRANSFER_REQUEST || message.kind == TRANSFER_MSN_REQUEST || message.kind == TRANSFER_MSN_GRANT ||
            message.kind == TRANSFER_READY || message.kind == TRANSFER_WRITTEN)
            this->recorder->coordinator.mark(event, message.tensor_id, message.kind, message.source_rank,
                                             recipient, message.destination_rank);
    };
    auto route_control_message = [&](int rank, ControlMessage control_message) {
        if (this->recorder) trace_control("route", control_message, rank);
        if (rank == this->rank) local_control_messages.push_back(std::move(control_message));
        else this->control_send_queue.push({rank, std::move(control_message)});
    };
    while (!this->worker_stop_requested && !this->pipeline_failed) {
        bool made_progress = false;
        ControlMessage control_message;
        while (this->control_recv_queue.pop(control_message))
            local_control_messages.push_back(std::move(control_message));
        RoutedControlMessage queued_control_message;
        while (this->scheduler_to_loader.pop(queued_control_message))
            route_control_message(queued_control_message.peer_rank, queued_control_message.message);
        size_t claim_bytes;
        if (this->io_to_coordinator_claim_requests.pop(claim_bytes)) {
            ControlMessage request{TENSOR_CLAIM_REQUEST, 0, this->rank, claim_rank};
            request.tensor_claim_request.bytes = claim_bytes;
            route_control_message(claim_rank, std::move(request));
            made_progress = true;
        }
        while (!local_control_messages.empty()) {
            control_message = std::move(local_control_messages.front());
            local_control_messages.pop_front();
            if (this->recorder) trace_control("dispatch", control_message, this->rank);
            switch (control_message.kind) {
                case TENSOR_CLAIM_REQUEST: {
                    if (this->rank != claim_rank) throw std::logic_error("tensor claim sent to the wrong rank");
                    int requester = control_message.source_rank;
                    // Each requester reports its own free capacity, which can exceed this rank's pool.
                    if (control_message.tensor_claim_request.bytes < 0)
                        throw std::logic_error("invalid claim staging budget");
                    auto ids = global_tensor_tasks->claim_batch(requester, control_message.tensor_claim_request.bytes);
                    route_control_message(requester, ControlMessage::claim_response(claim_rank, requester, std::move(ids)));
                    break;
                }
                case TENSOR_CLAIM_RESPONSE: {
                    auto &ids = control_message.claimed_tensor_ids;
                    size_t tensor_count = 0;
                    for (size_t i = 0; i < ids.size(); ++i) {
                        if (size_t(ids[i]) >= this->fused_tensors.size()) throw std::logic_error("invalid claimed tensor ID");
                        tensor_count += this->fused_tensors[ids[i]].tensor_count();
                        if (this->recorder) this->recorder->coordinator.mark("assigned", ids[i], i);
                    }
                    this->storage_read_tensor_count += tensor_count;
                    this->coordinator_to_io_claim_batches.push(std::move(ids));
                    break;
                }
                case TRANSFER_MSN_REQUEST: {
                    if (!transfer_msn_allocator) throw std::logic_error("MSN request sent to the wrong rank");
                    control_message.kind = TRANSFER_MSN_GRANT;
                    control_message.transfer_msn_grant.msn = transfer_msn_allocator->allocate(
                        control_message.source_rank, control_message.destination_rank);
                    route_control_message(control_message.destination_rank, control_message);
                    break;
                }
                case TRANSFER_MSN_GRANT:
                    // Only the data receiver relays the grant. A gap in its
                    // local MSN sequence must never delay the sender's grant.
                    if (this->rank == control_message.destination_rank)
                        route_control_message(control_message.source_rank, control_message);
                    [[fallthrough]];
                case TRANSFER_REQUEST: case TRANSFER_READY: case TRANSFER_WRITTEN:
                    this->loader_to_device_manager_control.push(control_message);
                    break;
                case RANK_DONE:
                    drained_ranks.insert(control_message.source_rank);
                    if (drained_ranks.size() == static_cast<size_t>(this->world_size))
                        for (int rank = 0; rank < this->world_size; ++rank)
                            route_control_message(rank, {FINISHED});
                    break;
                case FINISHED:
                    this->finish_control();
                    return;
                default: throw std::logic_error("unknown loader control message");
            }
            made_progress = true;
        }
        if (!reported_rank_drained && this->storage_io_drained && this->device_tensors_drained) {
            route_control_message(0, {RANK_DONE, 0, this->rank});
            reported_rank_drained = true;
            made_progress = true;
        }
        if (!made_progress) std::this_thread::yield();
    }
    this->finish_control();
}

} // namespace instanttensor
