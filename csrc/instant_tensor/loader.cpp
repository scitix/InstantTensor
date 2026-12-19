#include <instant_tensor/loader.hpp>
#include <instant_tensor/tracing/gpu_recorder.hpp>
#include <deque>
#include <set>

namespace instanttensor {
namespace {

class HostBufferCache {// NOTE: do not cache too many entries since get() is O(n)
    std::mutex mutex;
    vector<HostBufferCacheEntry> cached_host_buffers;
public:
    ~HostBufferCache() {
        std::lock_guard<std::mutex> lock(this->mutex);
        for(auto& entry : this->cached_host_buffers) {
            entry.deleter(entry.ptr);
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
        return HostBufferCacheEntry{NULL, 0, nullptr};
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

// Streams/events belong to their worker. Event completion, not CPU submission,
// authorizes returning a buffer to its allocator.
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

Loader::Loader(const vector<string>& filenames, int device, int rank, int world_size,
    size_t communicator, size_t staging_size, size_t device_buffer_size, size_t aligned_maximum_tensor_size,
    size_t chunk_size, size_t io_depth, int backend,
    vector<TensorInfo> tensors, bool trace_enabled)
    : tensors(std::move(tensors)), rank(rank), world_size(world_size),
      communicator(reinterpret_cast<ncclComm_t>(communicator)), staging_size(staging_size),
      device_buffer_size(device_buffer_size), aligned_maximum_tensor_size(aligned_maximum_tensor_size) {
    if (!cuda_binding::init()) throw std::runtime_error("CUDA runtime not loaded");
    if (this->world_size > 1 && (!this->communicator || !nccl_binding::init()))
        throw std::invalid_argument("distributed loading requires a NCCL communicator");
    if (this->rank < 0 || this->rank >= this->world_size || !io_depth || io_depth > MAX_IO_DEPTH ||
        !chunk_size || chunk_size > MAX_CHUNK_SIZE || chunk_size % PAGE_SIZE ||
        !this->aligned_maximum_tensor_size || this->aligned_maximum_tensor_size % TENSOR_ALIGNMENT)
        throw std::invalid_argument("invalid tensor pipeline configuration");
    if (!this->staging_size || this->staging_size % PAGE_SIZE)
        throw std::invalid_argument("staging_size must be positive and page aligned");
    if (this->device_buffer_size < TENSOR_ALIGNMENT || this->device_buffer_size % TENSOR_ALIGNMENT ||
        this->aligned_maximum_tensor_size > (this->device_buffer_size - TENSOR_ALIGNMENT) / 2)
        throw std::invalid_argument("device_buffer_size must fit both reserved regions and at least one shared alignment unit");
    for (const auto &tensor : this->tensors) {
        if (tensor.file_index >= filenames.size())
            throw std::invalid_argument("invalid tensor file index");
        const auto &target_ranks = tensor.target_ranks;
        if (!std::is_sorted(target_ranks.begin(), target_ranks.end()) ||
            std::adjacent_find(target_ranks.begin(), target_ranks.end()) != target_ranks.end())
            throw std::invalid_argument("tensor target ranks must be sorted and unique");
        for (int peer_rank : target_ranks) if (peer_rank < 0 || peer_rank >= this->world_size)
            throw std::invalid_argument("invalid tensor target rank");
        size_t padded_read_size = tensor.size
            ? ROUND_UP(tensor.file_offset % PAGE_SIZE + tensor.size, PAGE_SIZE) : 0;
        if (!target_ranks.empty() && (tensor.size > this->aligned_maximum_tensor_size ||
                                     padded_read_size > this->staging_size))
            throw std::invalid_argument("buffer cannot hold largest tensor");
    }
    auto &context = this->io_context;
    context.device_idx = device;
    context.backend = static_cast<Backend>(backend);
    context.io_alignment = PAGE_SIZE;
    context.chunk_size = chunk_size;
    context.io_depth = io_depth;
    context.staging_size = this->staging_size;
    context.chunks.resize(io_depth);
    if (trace_enabled) {
        this->recorder = std::make_unique<tracing::Recorder>(io_depth);
        context.read_timings = this->recorder->read_timings.data();
    }
    for (const auto &filename : filenames) context.file_info.push_back({filename, -1, 0});
    try {
        context.io_backend = make_io_backend(context.backend, context);
        this->uses_host_staging = context.io_backend->needs_host_buffer();
        this->open_files();
        this->init_buffer();
        this->init_threads();
    } catch (...) {
        this->worker_stop_requested = true;
        this->destroy_threads();
        this->destroy_buffer();
        this->close_files();
        throw;
    }
}

void Loader::open_files() {
    this->files_open = true; // Also close partially opened files on failure.
    this->io_context.io_backend->open_files();
    for (const auto &tensor : this->tensors) {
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

void Loader::init_buffer() {
    auto &context = this->io_context;
    CUDA_CHECK(cudaMalloc(&this->device_allocation, this->device_buffer_size));
    this->final_device_buffer = this->device_allocation;
    if (this->uses_host_staging) {
        context.host_staging_buffer_entry = host_buffer_cache->get(this->staging_size);
        if (!context.host_staging_buffer_entry.ptr) {
            if (posix_memalign(&this->staging_allocation, PAGE_SIZE, this->staging_size)) throw std::bad_alloc();
            CUDA_CHECK(cudaHostRegister(this->staging_allocation, this->staging_size, 0));
            context.host_staging_buffer_entry = {this->staging_allocation, this->staging_size, [](void *pointer) {
                CUDA_CHECK(cudaHostUnregister(pointer));
                free(pointer);
            }};
        }
        this->host_staging_registered = true;
        this->staging_allocation = context.host_staging_buffer_entry.ptr;
        context.host_staging_buffer = this->staging_allocation;
    } else {
        CUDA_CHECK(cudaMalloc(&this->staging_allocation, this->staging_size + PAGE_SIZE - 1));
        context.aligned_device_staging_buffer = aligned_pointer(this->staging_allocation, PAGE_SIZE);
    }
    context.io_backend->init_buffer();
    this->backend_buffer_initialized = true;
}

void Loader::init_threads() {
    auto &context = this->io_context;
    context.io_backend->init_threads();
    this->storage_io_thread = this->start_worker_thread(&Loader::run_storage_io, false);
    this->staging_to_device_copy_thread = this->start_worker_thread(&Loader::run_staging_to_device_copy, true);
    this->p2p_transfer_thread = this->start_worker_thread(&Loader::run_p2p_transfer, true);
    this->device_manager_thread = this->start_worker_thread(&Loader::run_device_manager, false);
    this->coordinator_thread = this->start_worker_thread(&Loader::run_coordinator, false);
}

void Loader::destroy_threads() {
    // Normal close lets the coordinator finish the distributed drain first.
    // Initialization failure sets worker_stop_requested before joining here.
    if (this->coordinator_thread.joinable()) this->coordinator_thread.join();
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
            if (body == &Loader::run_coordinator) {
                for (int rank = 0; rank < this->world_size; ++rank)
                    if (rank != this->rank) this->control_send_queue.push({rank, {FAILED, 0, this->rank, 0, 0, 0, 0, 0, 0}});
                this->distributed_loading_finished = true;
            }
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
        if (this->distributed_loading_finished || this->user_close_requested) throw std::runtime_error("No more tensors");
        std::this_thread::yield();
    }
}
void Loader::release(size_t tensor_id) { this->user_released_tensors.push(tensor_id); }
std::optional<RoutedControlMessage> Loader::take_control() {
    RoutedControlMessage message;
    while (!this->control_send_queue.pop(message)) {
        if (this->distributed_loading_finished.load()) {
            if (this->control_send_queue.pop(message)) return message;
            return std::nullopt;
        }
        std::this_thread::yield();
    }
    return message;
}
void Loader::receive_control(ControlMessage message) { this->control_recv_queue.push(message); }

unique_ptr<tracing::Recorder> Loader::take_trace() {
    if (!this->cleaned || !this->recorder) throw std::logic_error("no closed trace available");
    this->io_context.read_timings = nullptr;
    return std::move(this->recorder);
}

void Loader::close() {
    this->user_close_requested = true;
    if (!this->cleaned) {
        this->destroy_threads();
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
    this->check_error();
}

void Loader::destroy_buffer() {
    auto &context = this->io_context;
    if (this->backend_buffer_initialized) {
        context.io_backend->destroy_buffer();
        this->backend_buffer_initialized = false;
    }
    if (this->staging_allocation) {
        if (this->uses_host_staging) {
            if (this->host_staging_registered) {
                if (_env_cache_buffer()) host_buffer_cache->put(std::move(context.host_staging_buffer_entry));
                else context.host_staging_buffer_entry.deleter(this->staging_allocation);
                context.host_staging_buffer_entry = {nullptr, 0, nullptr};
                this->host_staging_registered = false;
            } else free(this->staging_allocation);
        } else CUDA_CHECK(cudaFree(this->staging_allocation));
        this->staging_allocation = nullptr;
    }
    if (this->device_allocation) {
        CUDA_CHECK(cudaFree(this->device_allocation));
        this->device_allocation = nullptr;
    }
}

void Loader::run_storage_io() {
    struct TensorReadState { size_t staging_offset, padded_read_size, submitted_read_bytes = 0, pending_chunk_count = 0; };
    BufferAllocator staging_allocator(this->staging_size, PAGE_SIZE);
    std::map<size_t, TensorReadState> tensor_reads;
    std::deque<size_t> tensors_awaiting_read_submission;
    std::optional<size_t> tensor_awaiting_staging_allocation;
    auto &context = this->io_context;
    vector<size_t> free_read_slots;
    vector<size_t> tensor_by_read_slot(context.io_depth);
    std::deque<size_t> read_slots_to_retry;
    for (size_t i = context.io_depth; i > 0; --i) free_read_slots.push_back(i - 1);
    auto finish_read_slot = [&](size_t read_slot) {
        size_t tensor_id = tensor_by_read_slot[read_slot];
        auto &tensor_read = tensor_reads.at(tensor_id);
        if (this->recorder) {
            const auto &read_timing = this->recorder->read_timings[read_slot];
            const auto &chunk = context.chunks[read_slot];
            this->recorder->io.span("read", tensor_id, read_timing.submitted, tracing::now(),
                                  chunk.file_offset, chunk.size);
            if (read_timing.finished)
                this->recorder->io.span("worker", tensor_id, read_timing.started, read_timing.finished, chunk.file_offset);
        }
        --tensor_read.pending_chunk_count;
        free_read_slots.push_back(read_slot);
        if (!tensor_read.pending_chunk_count && tensor_read.submitted_read_bytes == tensor_read.padded_read_size) {
            this->io_completion_queue.push({tensor_id, tensor_read.staging_offset, 0});
        }
    };
    try {
        while (!this->worker_stop_requested && !this->pipeline_failed) {
            bool made_progress = false;
            size_t tensor_id;
            while (this->staging_copy_to_io_buffer_releases.pop(tensor_id)) {
                auto tensor_read = tensor_reads.at(tensor_id);
                staging_allocator.release(tensor_read.staging_offset);
                if (this->recorder) this->recorder->io.mark("stage_free", tensor_id);
                tensor_reads.erase(tensor_id);
                made_progress = true;
            }
            if (!tensor_awaiting_staging_allocation && this->loader_to_io_tensor_requests.pop(tensor_id)) tensor_awaiting_staging_allocation = tensor_id;
            if (tensor_awaiting_staging_allocation) {
                tensor_id = *tensor_awaiting_staging_allocation;
                const auto &tensor = this->tensors[tensor_id];
                size_t padded_read_size = tensor.size ? ROUND_UP(tensor.file_offset % PAGE_SIZE + tensor.size, PAGE_SIZE) : 0;
                if (auto staging_offset = staging_allocator.allocate(padded_read_size)) {
                    if (this->recorder) this->recorder->io.mark("stage", tensor_id, *staging_offset, padded_read_size);
                    tensor_reads.emplace(tensor_id, TensorReadState{*staging_offset, padded_read_size});
                    this->io_to_loader_accepted_tensors.push(tensor_id);
                    tensor_awaiting_staging_allocation.reset();
                    if (padded_read_size) tensors_awaiting_read_submission.push_back(tensor_id);
                    else this->io_completion_queue.push({tensor_id, *staging_offset, 0});
                    made_progress = true;
                }
            }
            std::optional<size_t> read_slot;
            if (!read_slots_to_retry.empty()) {
                read_slot = read_slots_to_retry.front();
                read_slots_to_retry.pop_front();
            } else if (!free_read_slots.empty() && !tensors_awaiting_read_submission.empty()) {
                tensor_id = tensors_awaiting_read_submission.front();
                auto &tensor_read = tensor_reads.at(tensor_id);
                const auto &tensor = this->tensors[tensor_id];
                read_slot = free_read_slots.back();
                free_read_slots.pop_back();
                size_t aligned_file_offset = ROUND_DOWN(tensor.file_offset, PAGE_SIZE) + tensor_read.submitted_read_bytes;
                size_t physical_read_size = std::min(context.chunk_size, tensor_read.padded_read_size - tensor_read.submitted_read_bytes);
                // The final physical page can extend past EOF, but its logical
                // bytes must exist. Native read retries stop at that logical end.
                size_t logical_read_size = std::min(physical_read_size, static_cast<size_t>(context.file_info[tensor.file_index].size) - aligned_file_offset);
                Chunk chunk{};
                chunk.file_index = tensor.file_index;
                chunk.file_offset = aligned_file_offset;
                chunk.size = logical_read_size;
                chunk.staging_buffer_offset = tensor_read.staging_offset + tensor_read.submitted_read_bytes;
                chunk.io_state.rank_size = logical_read_size;
                chunk.io_state.rank_file_offset = aligned_file_offset;
                chunk.io_state.window_offset = tensor_read.staging_offset + tensor_read.submitted_read_bytes;
                chunk.io_state.io_request_id = static_cast<int>(*read_slot);
                context.chunks[*read_slot] = chunk;
                if (this->recorder) this->recorder->read_timings[*read_slot] = {tracing::now()};
                tensor_by_read_slot[*read_slot] = tensor_id;
                tensor_read.submitted_read_bytes += physical_read_size;
                ++tensor_read.pending_chunk_count;
                if (tensor_read.submitted_read_bytes == tensor_read.padded_read_size) tensors_awaiting_read_submission.pop_front();
            }
            if (read_slot) {
                auto result = context.io_backend->start_read_chunk(*read_slot);
                if (result == IOSubmitStatus::Retry) read_slots_to_retry.push_front(*read_slot);
                else if (result == IOSubmitStatus::Completed) finish_read_slot(*read_slot);
                made_progress = true;
            }
            // Poll after every submission: io_submit/io_uring_submit can block.
            vector<IOCompletion> completions;
            context.io_backend->poll(completions);
            for (auto &completion : completions) {
                if (completion.error) std::rethrow_exception(completion.error);
                if (completion.retry) read_slots_to_retry.push_back(completion.request_id);
                else finish_read_slot(completion.request_id);
                made_progress = true;
            }
            if (_env_debug()) this->io_statistics.observe({context.io_depth - free_read_slots.size()});
            if (this->storage_claims_exhausted && tensor_reads.empty() && !tensor_awaiting_staging_allocation) {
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
        this->recorder->copy, copy_stream.stream, this->copy_depth);
    std::array<GPUEvent, Loader::copy_depth> copy_events;
    struct CopySliceCompletion { size_t event_slot; bool is_final_slice; StagingCopyTask copy_task; };
    std::deque<CopySliceCompletion> in_flight_copy_slices;
    std::optional<StagingCopyTask> active_copy;
    size_t submitted_copy_bytes = 0, next_event_index = 0;
    while (!this->worker_stop_requested && !this->pipeline_failed) {
        bool made_progress = false;
        if (!in_flight_copy_slices.empty() && copy_events[in_flight_copy_slices.front().event_slot].is_complete()) {
            auto copy_slice = in_flight_copy_slices.front();
            in_flight_copy_slices.pop_front();
            if (gpu_recorder) gpu_recorder->complete(copy_slice.event_slot);
            if (copy_slice.is_final_slice) {
                this->staging_copy_to_io_buffer_releases.push(copy_slice.copy_task.tensor_id);
                this->S2D_completion_queue.push(copy_slice.copy_task);
            }
            made_progress = true;
        }
        StagingCopyTask queued_copy;
        if (!active_copy && this->S2D_submission_queue.pop(queued_copy)) {
            active_copy = queued_copy;
            submitted_copy_bytes = 0;
        }
        if (active_copy && in_flight_copy_slices.size() < this->copy_depth) {
            const auto &tensor = this->tensors[active_copy->tensor_id];
            size_t copy_size = std::min(this->copy_slice_size, tensor.size - submitted_copy_bytes);
            void *staging_base = this->uses_host_staging ? this->io_context.host_staging_buffer : this->io_context.aligned_device_staging_buffer;
            size_t event_slot = next_event_index++ % this->copy_depth;
            if (gpu_recorder)
                gpu_recorder->begin(event_slot, active_copy->tensor_id, submitted_copy_bytes, copy_size);
            if (copy_size) CUDA_CHECK(cudaMemcpyAsync(
                (char*)this->final_device_buffer + active_copy->device_offset + submitted_copy_bytes,
                (char*)staging_base + active_copy->staging_offset + tensor.file_offset % PAGE_SIZE + submitted_copy_bytes,
                copy_size, this->uses_host_staging ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice, copy_stream.stream));
            if (gpu_recorder) gpu_recorder->end(event_slot);
            CUDA_CHECK(cudaEventRecord(copy_events[event_slot].event, copy_stream.stream));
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
    GPUStream transfer_stream;
    unique_ptr<tracing::GPURecorder> gpu_recorder;
    if (this->recorder && this->world_size > 1) gpu_recorder = std::make_unique<tracing::GPURecorder>(
        this->recorder->transfer, transfer_stream.stream, this->transfer_depth);
    struct PendingTransfer {
        RankTransferTask task;
        GPUEvent completion;
    };
    std::array<PendingTransfer, Loader::transfer_depth> pending_transfers;
    int64_t next_submission_msn = 0, next_completion_msn = 0;
    while (!this->worker_stop_requested && !this->pipeline_failed) {
        bool made_progress = false;
        // The stream completes in MSN order. Only the oldest event needs polling.
        while (next_completion_msn < next_submission_msn) {
            auto &oldest = pending_transfers[next_completion_msn % this->transfer_depth];
            if (!oldest.completion.is_complete()) break;
            if (gpu_recorder) gpu_recorder->complete(next_completion_msn % this->transfer_depth);
            this->transfer_completion_queue.push(oldest.task);
            ++next_completion_msn;
            made_progress = true;
        }
        auto &slot = pending_transfers[next_submission_msn % this->transfer_depth];
        if (next_submission_msn - next_completion_msn < this->transfer_depth &&
            this->transfer_submission_queue.pop(slot.task)) {
            const auto &transfer_task = slot.task;
            if (transfer_task.local_msn != next_submission_msn) throw std::logic_error("out-of-order NCCL MSN");
            void *tensor_data = (char*)this->final_device_buffer + transfer_task.device_offset;
            if (gpu_recorder)
                gpu_recorder->begin(next_submission_msn % this->transfer_depth, transfer_task.tensor_id,
                                    transfer_task.peer_rank, transfer_task.local_msn);
            if (transfer_task.is_send) NCCL_CHECK(ncclSend(tensor_data, this->tensors[transfer_task.tensor_id].size,
                ncclInt8, transfer_task.peer_rank, this->communicator, transfer_stream.stream));
            else NCCL_CHECK(ncclRecv(tensor_data, this->tensors[transfer_task.tensor_id].size,
                ncclInt8, transfer_task.peer_rank, this->communicator, transfer_stream.stream));
            if (gpu_recorder) gpu_recorder->end(next_submission_msn % this->transfer_depth);
            CUDA_CHECK(cudaEventRecord(slot.completion.event, transfer_stream.stream));
            ++next_submission_msn;
            made_progress = true;
        }
        if (!made_progress) std::this_thread::yield();
    }
    if (gpu_recorder) gpu_recorder->finish();
}

void Loader::run_device_manager() {
    struct DeviceTensorState {
        size_t device_offset;
        int pool_index, buffer_phase, origin_rank;
        bool user_reference_released = false, forwarding_reference_released = false;
    };
    std::array<BufferAllocator, 3> device_pool_allocators{
        BufferAllocator(this->aligned_maximum_tensor_size, TENSOR_ALIGNMENT),
        BufferAllocator(this->aligned_maximum_tensor_size, TENSOR_ALIGNMENT),
        BufferAllocator(this->device_buffer_size - 2 * this->aligned_maximum_tensor_size, TENSOR_ALIGNMENT)};
    std::array<size_t, 3> device_pool_offsets{0, this->aligned_maximum_tensor_size, 2 * this->aligned_maximum_tensor_size};
    std::map<size_t, DeviceTensorState> device_tensors;
    std::deque<StagingCopyTask> copies_awaiting_device_memory;
    std::deque<ControlMessage> pending_transfer_requests;
    std::map<int64_t, ControlMessage> transfer_grants_by_msn;
    int64_t next_submission_msn = 0;
    size_t pending_transfer_count = 0;
    size_t delivered_tensor_count = 0, expected_tensor_count = 0, pending_staging_copy_count = 0;
    for (const auto &tensor : this->tensors)
        expected_tensor_count += std::binary_search(tensor.target_ranks.begin(), tensor.target_ranks.end(), this->rank);

    auto try_allocate_device_tensor = [&](size_t tensor_id, int buffer_phase, int origin_rank) {
        if (device_tensors.count(tensor_id)) throw std::logic_error("duplicate tensor allocation");
        // b0 dependencies increase rank; after the sole wrap they enter b1,
        // whose dependencies again increase rank. Never borrow the other
        // phase's reserved capacity: that would reintroduce a memory wait cycle.
        for (int pool_index : {buffer_phase, 2}) {
            if (auto aligned_pool_offset = device_pool_allocators[pool_index].allocate(this->tensors[tensor_id].size)) {
                if (this->recorder) this->recorder->device.mark("device", tensor_id, origin_rank, pool_index);
                device_tensors.emplace(tensor_id, DeviceTensorState{
                    device_pool_offsets[pool_index] + *aligned_pool_offset, pool_index, buffer_phase, origin_rank});
                return true;
            }
        }
        return false;
    };
    auto deliver_and_forward_tensor = [&](size_t tensor_id) {
        auto &tensor_state = device_tensors.at(tensor_id);
        if (this->recorder) this->recorder->device.mark("ready", tensor_id);
        ++delivered_tensor_count;
        if (this->user_close_requested) tensor_state.user_reference_released = true;
        else this->user_ready_tensors.push({tensor_id, (char*)this->final_device_buffer + tensor_state.device_offset, this->tensors[tensor_id].size});
        const auto &target_ranks = this->tensors[tensor_id].target_ranks;
        auto current_rank_position = std::find(target_ranks.begin(), target_ranks.end(), this->rank);
        if (current_rank_position == target_ranks.end()) throw std::logic_error("unsolicited tensor");
        int next_rank = target_ranks[(current_rank_position - target_ranks.begin() + 1) % target_ranks.size()];
        if (next_rank == tensor_state.origin_rank) tensor_state.forwarding_reference_released = true;
        else {
            int buffer_phase = tensor_state.buffer_phase + (this->rank > next_rank);
            if (buffer_phase > 1) throw std::logic_error("tensor crossed rank ring twice");
            this->scheduler_to_loader.push({next_rank, {TRANSFER_REQUEST, static_cast<int64_t>(tensor_id), this->rank,
                next_rank, tensor_state.origin_rank, buffer_phase, 0, 0, 0}});
        }
    };
    auto release_unused_tensors = [&]() {
        bool made_progress = false;
        for (auto it = device_tensors.begin(); it != device_tensors.end();) {
            auto &tensor_state = it->second;
            if (this->user_close_requested) tensor_state.user_reference_released = true;
            if (tensor_state.user_reference_released && tensor_state.forwarding_reference_released) {
                device_pool_allocators[tensor_state.pool_index].release(
                    tensor_state.device_offset - device_pool_offsets[tensor_state.pool_index]);
                if (this->recorder) this->recorder->device.mark("free", it->first);
                it = device_tensors.erase(it);
                made_progress = true;
            } else ++it;
        }
        return made_progress;
    };
    auto process_transfers = [&]() {
        bool made_progress = false;
        RankTransferTask completed_transfer;
        while (this->transfer_completion_queue.pop(completed_transfer)) {
            if (completed_transfer.is_send) device_tensors.at(completed_transfer.tensor_id).forwarding_reference_released = true;
            else deliver_and_forward_tensor(completed_transfer.tensor_id);
            --pending_transfer_count;
            made_progress = true;
        }
        made_progress |= release_unused_tensors();

        ControlMessage control_message;
        while (this->loader_to_device_manager_control.pop(control_message)) {
            if (control_message.kind == TRANSFER_REQUEST) pending_transfer_requests.push_back(control_message);
            else if (control_message.kind == TRANSFER_MSN_GRANT) {
                int64_t local_msn = this->rank == control_message.source_rank ? control_message.source_msn : control_message.destination_msn;
                if (local_msn < next_submission_msn || !transfer_grants_by_msn.emplace(local_msn, control_message).second)
                    throw std::logic_error("duplicate or stale MSN grant");
            } else throw std::logic_error("unexpected CUDA control message");
            made_progress = true;
        }
        // Try remote requests before local copies, preventing continuous local
        // IO from starving a tensor that already occupies an upstream buffer.
        for (auto it = pending_transfer_requests.begin(); it != pending_transfer_requests.end();) {
            if (try_allocate_device_tensor(it->tensor_id, it->buffer_phase, it->origin_rank)) {
                auto msn_request = *it;
                msn_request.kind = TRANSFER_MSN_REQUEST;
                // A numbered message already has both buffers reserved and its
                // source data ready. Allocation must never block an MSN window.
                this->scheduler_to_loader.push({this->msn_allocator_rank(), msn_request});
                it = pending_transfer_requests.erase(it);
                made_progress = true;
            } else ++it;
        }
        // Only a gap in the local MSN sequence delays submission.
        while (!transfer_grants_by_msn.empty() && transfer_grants_by_msn.begin()->first == next_submission_msn) {
            const auto &grant = transfer_grants_by_msn.begin()->second;
            bool is_send = this->rank == grant.source_rank;
            size_t tensor_id = grant.tensor_id;
            if (this->recorder) {
                this->recorder->device.mark(is_send ? "send" : "recv", tensor_id, next_submission_msn, grant.global_msn);
            }
            this->transfer_submission_queue.push({tensor_id, device_tensors.at(tensor_id).device_offset,
                static_cast<int>(is_send ? grant.destination_rank : grant.source_rank), is_send, next_submission_msn});
            transfer_grants_by_msn.erase(transfer_grants_by_msn.begin());
            ++next_submission_msn;
            ++pending_transfer_count;
            made_progress = true;
        }
        return made_progress;
    };

    while (!this->worker_stop_requested && !this->pipeline_failed) {
        bool made_progress = false;
        size_t tensor_id;
        // user -> scheduler
        while (this->user_released_tensors.pop(tensor_id)) {
            device_tensors.at(tensor_id).user_reference_released = true;
            made_progress = true;
        }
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
        if (delivered_tensor_count == expected_tensor_count && device_tensors.empty()) {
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
        global_tensor_tasks = std::make_unique<TensorTaskPool>(this->tensors, this->world_size);
    if (this->rank == this->msn_allocator_rank())
        transfer_msn_allocator = std::make_unique<MessageSequencer>(this->world_size);
    std::deque<ControlMessage> local_control_messages;
    std::set<int> drained_ranks;
    bool reported_rank_drained = false;
    auto trace_control = [&](const char *event, const ControlMessage &message, int recipient) {
        if (message.kind == TENSOR_CLAIM_REQUEST ||
            (message.kind == TENSOR_CLAIM_RESPONSE && message.tensor_id >= 0) ||
            message.kind == TRANSFER_REQUEST || message.kind == TRANSFER_MSN_REQUEST || message.kind == TRANSFER_MSN_GRANT)
            this->recorder->coordinator.mark(event, message.tensor_id, message.kind, message.source_rank, recipient);
    };
    auto route_control_message = [&](int rank, ControlMessage control_message) {
        if (this->recorder) trace_control("route", control_message, rank);
        if (rank == this->rank) local_control_messages.push_back(control_message);
        else this->control_send_queue.push({rank, control_message});
    };
    const ControlMessage claim_request{TENSOR_CLAIM_REQUEST, 0, this->rank, claim_rank, 0, 0, 0, 0, 0};
    route_control_message(claim_rank, claim_request);
    while (!this->worker_stop_requested && !this->pipeline_failed) {
        bool made_progress = false;
        ControlMessage control_message;
        while (this->control_recv_queue.pop(control_message)) local_control_messages.push_back(control_message);
        RoutedControlMessage queued_control_message;
        while (this->scheduler_to_loader.pop(queued_control_message))
            route_control_message(queued_control_message.peer_rank, queued_control_message.message);
        size_t accepted_tensor_id;
        if (this->io_to_loader_accepted_tensors.pop(accepted_tensor_id)) {
            route_control_message(claim_rank, claim_request);
            made_progress = true;
        }
        while (!local_control_messages.empty()) {
            control_message = local_control_messages.front();
            local_control_messages.pop_front();
            if (this->recorder) trace_control("dispatch", control_message, this->rank);
            switch (control_message.kind) {
                case TENSOR_CLAIM_REQUEST:
                    if (this->rank != claim_rank) throw std::logic_error("tensor claim sent to the wrong rank");
                    route_control_message(control_message.source_rank, {TENSOR_CLAIM_RESPONSE,
                        global_tensor_tasks->claim(control_message.source_rank), claim_rank, control_message.source_rank, 0, 0, 0, 0, 0});
                    break;
                case TENSOR_CLAIM_RESPONSE:
                    if (control_message.tensor_id < 0) this->storage_claims_exhausted = true;
                    else {
                        if (this->recorder) this->recorder->coordinator.mark("assigned", control_message.tensor_id);
                        ++this->storage_read_tensor_count;
                        this->loader_to_io_tensor_requests.push(control_message.tensor_id);
                    }
                    break;
                case TRANSFER_MSN_REQUEST: {
                    if (this->rank != this->msn_allocator_rank()) throw std::logic_error("MSN request sent to the wrong rank");
                    auto assigned_sequences = transfer_msn_allocator->allocate(control_message.source_rank, control_message.destination_rank);
                    control_message.kind = TRANSFER_MSN_GRANT;
                    control_message.source_msn = assigned_sequences.source;
                    control_message.destination_msn = assigned_sequences.destination;
                    control_message.global_msn = assigned_sequences.global;
                    route_control_message(control_message.source_rank, control_message);
                    route_control_message(control_message.destination_rank, control_message);
                    break;
                }
                case TRANSFER_REQUEST: case TRANSFER_MSN_GRANT:
                    this->loader_to_device_manager_control.push(control_message);
                    break;
                case RANK_DONE:
                    drained_ranks.insert(control_message.source_rank);
                    if (drained_ranks.size() == static_cast<size_t>(this->world_size))
                        for (int rank = 0; rank < this->world_size; ++rank)
                            route_control_message(rank, {FINISHED, 0, 0, 0, 0, 0, 0, 0, 0});
                    break;
                case FINISHED:
                    this->distributed_loading_finished = true;
                    return;
                case FAILED:
                    this->fail("Distributed tensor loading failed on rank " + std::to_string(control_message.source_rank));
                    break;
                default: throw std::logic_error("unknown loader control message");
            }
            made_progress = true;
        }
        if (!reported_rank_drained && this->storage_io_drained && this->device_tensors_drained) {
            route_control_message(0, {RANK_DONE, 0, this->rank, 0, 0, 0, 0, 0, 0});
            reported_rank_drained = true;
            made_progress = true;
        }
        if (!made_progress) std::this_thread::yield();
    }
    if (this->pipeline_failed)
        for (int rank = 0; rank < this->world_size; ++rank)
            if (rank != this->rank) this->control_send_queue.push({rank, {FAILED, 0, this->rank, 0, 0, 0, 0, 0, 0}});
    this->distributed_loading_finished = true;
}

} // namespace instanttensor
