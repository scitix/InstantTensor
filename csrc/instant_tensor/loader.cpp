#include <instant_tensor/loader.hpp>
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
    bool ready() const {
        auto result = cudaEventQuery(this->event);
        if (cudaErrorIsNotReady(result)) return false;
        CUDA_CHECK(result);
        return true;
    }
};
}

Loader::Loader(const vector<string>& filenames, int device, int rank, int world_size,
    size_t communicator, size_t staging_size, size_t device_size, size_t maximum_tensor_size,
    size_t chunk_size, size_t io_depth, size_t concurrency, int backend,
    const vector<std::array<size_t, 3>>& tensor_ranges, const vector<vector<int>>& demand)
    : rank(rank), world_size(world_size),
      communicator(reinterpret_cast<ncclComm_t>(communicator)), staging_size(staging_size),
      device_size(device_size), maximum_tensor_size(maximum_tensor_size) {
    if (!cuda_binding::init()) throw std::runtime_error("CUDA runtime not loaded");
    if (world_size > 1 && (!communicator || !nccl_binding::init()))
        throw std::invalid_argument("distributed loading requires a NCCL communicator");
    if (rank < 0 || rank >= world_size || !io_depth || io_depth > MAX_IO_DEPTH ||
        !chunk_size || chunk_size > MAX_CHUNK_SIZE || chunk_size % PAGE_SIZE ||
        maximum_tensor_size % 16 || maximum_tensor_size > device_size / 2 ||
        demand.size() != tensor_ranges.size())
        throw std::invalid_argument("invalid tensor pipeline configuration");
    for (size_t i = 0; i < tensor_ranges.size(); ++i) {
        const auto &t = tensor_ranges[i];
        if (t[0] >= filenames.size() || t[1] > SIZE_MAX - t[2])
            throw std::invalid_argument("invalid tensor file range");
        if (!std::is_sorted(demand[i].begin(), demand[i].end()) ||
            std::adjacent_find(demand[i].begin(), demand[i].end()) != demand[i].end())
            throw std::invalid_argument("tensor demand must contain sorted unique ranks");
        for (int peer : demand[i]) if (peer < 0 || peer >= world_size)
            throw std::invalid_argument("invalid tensor demand rank");
        if (!demand[i].empty() && (t[2] > maximum_tensor_size ||
            (t[2] && ROUND_UP(t[1] % PAGE_SIZE + t[2], PAGE_SIZE) > staging_size)))
            throw std::invalid_argument("buffer cannot hold largest tensor");
        this->tensors.push_back({t[0], t[1], t[2], demand[i]});
    }
    auto &context = this->io_context;
    context.device_idx = device;
    context.backend = static_cast<Backend>(backend);
    context.rank_alignment = PAGE_SIZE;
    context.rank_chunk_size = chunk_size;
    context.io_depth = io_depth;
    context.concurrency = concurrency;
    context.buffer_size = staging_size;
    context.chunks.resize(io_depth);
    for (const auto &filename : filenames) context.file_info.push_back({filename, -1, 0});
    try {
        CUDA_CHECK(cudaSetDevice(device));
        context.io_backend = make_io_backend(context.backend, context);
        this->host_staging = context.io_backend->needs_host_buffer();
        context.io_backend->validate_config();
        this->files_open = true;
        context.io_backend->open_files();
        for (const auto &t : this->tensors)
            if (t.offset + t.size > static_cast<size_t>(context.file_info[t.file].size))
                throw std::runtime_error("Tensor extends beyond end of file");
        CUDA_CHECK(cudaMalloc(&this->device_raw, std::max(device_size, size_t(16))));
        this->device_buffer = this->device_raw;
        if (staging_size) {
            if (this->host_staging) {
                context.host_buffer_entry = host_buffer_cache->get(staging_size);
                if (!context.host_buffer_entry.ptr) {
                    if (posix_memalign(&this->staging_raw, PAGE_SIZE, staging_size)) throw std::bad_alloc();
                    CUDA_CHECK(cudaHostRegister(this->staging_raw, staging_size, 0));
                    context.host_buffer_entry = {this->staging_raw, staging_size, [](void *pointer) {
                        CUDA_CHECK(cudaHostUnregister(pointer));
                        free(pointer);
                    }};
                }
                this->registered_host = true;
                this->staging_raw = context.host_buffer_entry.ptr;
                context.host_buffer = this->staging_raw;
            } else {
                CUDA_CHECK(cudaMalloc(&this->staging_raw, staging_size + PAGE_SIZE - 1));
                context.device_buffer = aligned_pointer(this->staging_raw, PAGE_SIZE);
            }
            context.io_backend->init_buffer();
            this->backend_buffer = true;
        }
        context.io_backend->init_threads();
        this->io_thread = this->worker(&Loader::run_io, false);
        this->copy_thread = this->worker(&Loader::run_copy, true);
        this->transfer_thread = this->worker(&Loader::run_transfer, true);
        this->cuda_thread = this->worker(&Loader::run_cuda, false);
        this->loader_thread = this->worker(&Loader::run_loader, false);
    } catch (...) {
        this->stopping = true;
        this->cleanup();
        throw;
    }
}

Loader::~Loader() {
    try { this->close(); } catch (...) {}
}

std::thread Loader::worker(void (Loader::*body)(), bool cuda) {
    return std::thread([this, body, cuda]() {
        try {
            if (cuda) CUDA_CHECK(cudaSetDevice(this->io_context.device_idx));
            (this->*body)();
        } catch (...) {
            this->record_error(std::current_exception());
            if (body == &Loader::run_loader) {
                for (int rank = 0; rank < this->world_size; ++rank)
                    if (rank != this->rank) this->outgoing.push({rank, {Failed, 0, this->rank, 0, 0, 0, 0, 0, 0}});
                this->finished = true;
            }
        }
    });
}

void Loader::record_error(std::exception_ptr error) {
    std::lock_guard<std::mutex> guard(this->error_mutex);
    if (!this->error) this->error = error;
    this->failed.store(true);
}
void Loader::fail(const string& message) {
    this->record_error(std::make_exception_ptr(std::runtime_error(message)));
}
void Loader::check_error() {
    if (!this->failed.load()) return;
    std::lock_guard<std::mutex> guard(this->error_mutex);
    std::rethrow_exception(this->error);
}
TensorReady Loader::next() {
    TensorReady result;
    for (;;) {
        this->check_error();
        if (this->ready.pop(result)) return result;
        if (this->finished || this->closing) throw std::runtime_error("No more tensors");
        std::this_thread::yield();
    }
}
void Loader::release(size_t id) { this->user_releases.push(id); }
std::optional<RoutedMessage> Loader::take_control() {
    RoutedMessage message;
    while (!this->outgoing.pop(message)) {
        if (this->finished.load()) {
            if (this->outgoing.pop(message)) return message;
            return std::nullopt;
        }
        std::this_thread::yield();
    }
    return message;
}
void Loader::receive_control(ControlMessage message) { this->incoming.push(message); }

void Loader::close() {
    this->closing = true;
    if (this->loader_thread.joinable()) this->loader_thread.join();
    this->stopping = true;
    this->cleanup();
    this->check_error();
}

void Loader::cleanup() {
    if (this->cleaned) return;
    for (auto *thread : {&this->io_thread, &this->cuda_thread, &this->copy_thread, &this->transfer_thread})
        if (thread->joinable()) thread->join();
    CUDA_CHECK(cudaSetDevice(this->io_context.device_idx));
    auto &context = this->io_context;
    if (context.io_backend) {
        context.io_backend->destroy_threads();
        if (this->backend_buffer) {
            context.io_backend->destroy_buffer();
            this->backend_buffer = false;
        }
    }
    if (this->staging_raw) {
        if (this->host_staging) {
            if (this->registered_host) {
                if (_env_cache_buffer()) host_buffer_cache->put(std::move(context.host_buffer_entry));
                else context.host_buffer_entry.deleter(this->staging_raw);
                context.host_buffer_entry = {nullptr, 0, nullptr};
                this->registered_host = false;
            } else free(this->staging_raw);
        } else CUDA_CHECK(cudaFree(this->staging_raw));
        this->staging_raw = nullptr;
    }
    if (this->device_raw) {
        CUDA_CHECK(cudaFree(this->device_raw));
        this->device_raw = nullptr;
    }
    if (this->files_open) {
        context.io_backend->close_files();
        this->files_open = false;
    }
    this->cleaned = true;
    if (_env_debug()) {
        auto io = this->io_statistics.averages();
        auto cuda = this->cuda_statistics.averages();
        debug_log("Average queue depth: IO=%.3f, IO_READY=%.3f, CUDA=%.3f", io[0], cuda[0], cuda[1]);
    }
}

void Loader::run_io() {
    struct Read { size_t offset, allocation_size, submitted = 0, pending = 0; };
    BufferAllocator allocator(this->staging_size);
    std::map<size_t, Read> reads;
    std::deque<size_t> submitting;
    std::optional<size_t> waiting;
    auto &context = this->io_context;
    vector<size_t> free_slots;
    vector<size_t> slot_tensor(context.io_depth);
    std::deque<size_t> retries;
    for (size_t i = context.io_depth; i > 0; --i) free_slots.push_back(i - 1);
    auto complete = [&](size_t slot) {
        size_t id = slot_tensor[slot];
        auto &read = reads.at(id);
        --read.pending;
        free_slots.push_back(slot);
        if (!read.pending && read.submitted == read.allocation_size) {
            this->io_ready.push({id, read.offset, 0});
        }
    };
    try {
        while (!this->stopping && !this->failed) {
            bool progress = false;
            size_t id;
            while (this->staging_releases.pop(id)) {
                auto read = reads.at(id);
                allocator.release(read.offset, read.allocation_size);
                reads.erase(id);
                progress = true;
            }
            if (!waiting && this->io_tasks.pop(id)) waiting = id;
            if (waiting) {
                id = *waiting;
                const auto &tensor = this->tensors[id];
                size_t size = tensor.size ? ROUND_UP(tensor.offset % PAGE_SIZE + tensor.size, PAGE_SIZE) : 0;
                if (auto offset = allocator.allocate(size, PAGE_SIZE)) {
                    reads.emplace(id, Read{*offset, size});
                    this->io_accepted.push(id);
                    waiting.reset();
                    if (size) submitting.push_back(id);
                    else this->io_ready.push({id, *offset, 0});
                    progress = true;
                }
            }
            std::optional<size_t> slot;
            if (!retries.empty()) {
                slot = retries.front(); retries.pop_front();
            } else if (!free_slots.empty() && !submitting.empty()) {
                id = submitting.front();
                auto &read = reads.at(id);
                const auto &tensor = this->tensors[id];
                slot = free_slots.back(); free_slots.pop_back();
                size_t offset = ROUND_DOWN(tensor.offset, PAGE_SIZE) + read.submitted;
                size_t size = std::min(context.rank_chunk_size, read.allocation_size - read.submitted);
                // The final physical page can extend past EOF, but its logical
                // bytes must exist. Native read retries stop at that logical end.
                size_t logical = std::min(size, static_cast<size_t>(context.file_info[tensor.file].size) - offset);
                Chunk chunk{};
                chunk.file_index = tensor.file; chunk.file_offset = offset; chunk.size = logical;
                chunk.device_buffer_offset = read.offset + read.submitted;
                chunk.io_state.rank_size = logical;
                chunk.io_state.rank_file_offset = offset;
                chunk.io_state.window_offset = read.offset + read.submitted;
                chunk.io_state.io_request_id = static_cast<int>(*slot);
                context.chunks[*slot] = chunk;
                slot_tensor[*slot] = id;
                read.submitted += size; ++read.pending;
                if (read.submitted == read.allocation_size) submitting.pop_front();
            }
            if (slot) {
                auto result = context.io_backend->start_read_chunk(*slot);
                if (result == IOSubmitStatus::Retry) retries.push_front(*slot);
                else if (result == IOSubmitStatus::Completed) complete(*slot);
                progress = true;
            }
            // Poll after every submission: io_submit/io_uring_submit can block.
            vector<IOCompletion> completions;
            context.io_backend->poll(completions);
            for (auto &completion : completions) {
                if (completion.error) std::rethrow_exception(completion.error);
                if (completion.retry) retries.push_back(completion.request_id);
                else complete(completion.request_id);
                progress = true;
            }
            if (_env_debug()) this->io_statistics.observe({context.io_depth - free_slots.size()});
            if (this->claims_done && reads.empty() && !waiting) {
                this->io_done = true;
                return;
            }
            if (!progress) std::this_thread::yield();
        }
        context.io_backend->abort();
    } catch (...) {
        auto error = std::current_exception();
        context.io_backend->abort();
        std::rethrow_exception(error);
    }
}

void Loader::run_copy() {
    GPUStream stream;
    std::array<GPUEvent, 2> events;
    struct Slice { size_t slot; bool last; CopyJob job; };
    std::deque<Slice> pending;
    std::optional<CopyJob> job;
    size_t submitted = 0, sequence = 0;
    while (!this->stopping && !this->failed) {
        bool progress = false;
        if (!pending.empty() && events[pending.front().slot].ready()) {
            auto slice = pending.front(); pending.pop_front();
            if (slice.last) {
                this->staging_releases.push(slice.job.id);
                this->copy_done.push(slice.job);
            }
            progress = true;
        }
        CopyJob next;
        if (!job && this->copy_tasks.pop(next)) { job = next; submitted = 0; }
        if (job && pending.size() < 2) {
            const auto &tensor = this->tensors[job->id];
            size_t size = std::min(size_t(16 << 20), tensor.size - submitted);
            void *source = this->host_staging ? this->io_context.host_buffer : this->io_context.device_buffer;
            if (size) CUDA_CHECK(cudaMemcpyAsync(
                (char*)this->device_buffer + job->device_offset + submitted,
                (char*)source + job->staging_offset + tensor.offset % PAGE_SIZE + submitted,
                size, this->host_staging ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice, stream.stream));
            size_t slot = sequence++ % 2;
            CUDA_CHECK(cudaEventRecord(events[slot].event, stream.stream));
            submitted += size;
            bool last = submitted == tensor.size;
            pending.push_back({slot, last, *job});
            if (last) job.reset();
            progress = true;
        }
        if (!progress) std::this_thread::yield();
    }
    // H2D/D2D has no peer dependency; finish submitted reads before pool teardown.
    for (const auto &slice : pending) CUDA_CHECK(cudaEventSynchronize(events[slice.slot].event));
}

void Loader::run_transfer() {
    GPUStream stream;
    GPUEvent event;
    std::optional<TransferJob> active;
    int64_t current_msn = 0;
    while (!this->stopping && !this->failed) {
        bool progress = false;
        if (active && event.ready()) {
            this->transfer_done.push(*active);
            active.reset();
            ++current_msn;
            progress = true;
        }
        TransferJob job;
        if (!active && this->transfer_tasks.pop(job)) {
            if (job.msn != current_msn) throw std::logic_error("out-of-order NCCL MSN");
            void *pointer = (char*)this->device_buffer + job.offset;
            if (job.send) NCCL_CHECK(ncclSend_fn(pointer, this->tensors[job.id].size,
                ncclInt8, job.peer, this->communicator, stream.stream));
            else NCCL_CHECK(ncclRecv_fn(pointer, this->tensors[job.id].size,
                ncclInt8, job.peer, this->communicator, stream.stream));
            CUDA_CHECK(cudaEventRecord(event.event, stream.stream));
            active = job;
            progress = true;
        }
        if (!progress) std::this_thread::yield();
    }
}

void Loader::run_cuda() {
    struct Resident {
        size_t offset;
        int pool, phase, origin;
        bool user_done = false, forwarding_done = false;
    };
    std::array<BufferAllocator, 3> pools{BufferAllocator(this->maximum_tensor_size),
        BufferAllocator(this->maximum_tensor_size),
        BufferAllocator(this->device_size - 2 * this->maximum_tensor_size)};
    std::array<size_t, 3> bases{0, this->maximum_tensor_size, 2 * this->maximum_tensor_size};
    std::map<size_t, Resident> residents;
    std::deque<CopyJob> waiting_copies;
    std::deque<ControlMessage> offers;
    std::map<int64_t, ControlMessage> grants;
    int64_t current_msn = 0;
    bool transfer_active = false;
    size_t delivered = 0, expected = 0, copies_pending = 0;
    for (const auto &tensor : this->tensors)
        expected += std::binary_search(tensor.ranks.begin(), tensor.ranks.end(), this->rank);

    auto reserve = [&](size_t id, int phase, int origin) {
        if (residents.count(id)) throw std::logic_error("duplicate tensor allocation");
        // b0 dependencies increase rank; after the sole wrap they enter b1,
        // whose dependencies again increase rank. Never borrow the other
        // phase's reserved capacity: that would reintroduce a memory wait cycle.
        for (int pool : {phase, 2}) {
            if (auto offset = pools[pool].allocate(this->tensors[id].size, 16)) {
                residents.emplace(id, Resident{bases[pool] + *offset, pool, phase, origin});
                return true;
            }
        }
        return false;
    };
    auto publish = [&](size_t id) {
        auto &resident = residents.at(id);
        ++delivered;
        if (this->closing) resident.user_done = true;
        else this->ready.push({id, (char*)this->device_buffer + resident.offset, this->tensors[id].size});
        const auto &ranks = this->tensors[id].ranks;
        auto position = std::find(ranks.begin(), ranks.end(), this->rank);
        if (position == ranks.end()) throw std::logic_error("unsolicited tensor");
        int next = ranks[(position - ranks.begin() + 1) % ranks.size()];
        if (next == resident.origin) resident.forwarding_done = true;
        else {
            int phase = resident.phase + (this->rank > next);
            if (phase > 1) throw std::logic_error("tensor crossed rank ring twice");
            this->cuda_control.push({next, {Offer, static_cast<int64_t>(id), this->rank,
                next, resident.origin, phase, 0, 0, 0}});
        }
    };
    while (!this->stopping && !this->failed) {
        bool progress = false;
        size_t id;
        while (this->user_releases.pop(id)) {
            residents.at(id).user_done = true;
            progress = true;
        }
        CopyJob copy;
        while (this->copy_done.pop(copy)) { --copies_pending; publish(copy.id); progress = true; }
        TransferJob transfer;
        if (this->transfer_done.pop(transfer)) {
            if (transfer.send) residents.at(transfer.id).forwarding_done = true;
            else publish(transfer.id);
            ++current_msn;
            transfer_active = false;
            progress = true;
        }
        for (auto it = residents.begin(); it != residents.end();) {
            auto &resident = it->second;
            if (this->closing) resident.user_done = true;
            if (resident.user_done && resident.forwarding_done) {
                pools[resident.pool].release(resident.offset - bases[resident.pool], this->tensors[it->first].size);
                it = residents.erase(it);
                progress = true;
            } else ++it;
        }
        ControlMessage message;
        while (this->cuda_messages.pop(message)) {
            if (message[0] == Offer) offers.push_back(message);
            else if (message[0] == SequenceGrant) {
                int64_t msn = this->rank == message[2] ? message[6] : message[7];
                if (msn < current_msn || !grants.emplace(msn, message).second)
                    throw std::logic_error("duplicate or stale MSN grant");
            } else throw std::logic_error("unexpected CUDA control message");
            progress = true;
        }
        while (this->io_ready.pop(copy)) waiting_copies.push_back(copy);
        // Try remote requests before local copies, preventing continuous local
        // IO from starving a tensor that already occupies an upstream buffer.
        for (auto it = offers.begin(); it != offers.end();) {
            if (reserve((*it)[1], (*it)[5], (*it)[4])) {
                auto request = *it;
                request[0] = SequenceRequest;
                // A numbered message already has both buffers reserved and its
                // source data ready. Allocation must never block an MSN window.
                this->cuda_control.push({0, request});
                it = offers.erase(it);
                progress = true;
            } else ++it;
        }
        for (auto it = waiting_copies.begin(); it != waiting_copies.end();) {
            if (reserve(it->id, 0, this->rank)) {
                it->device_offset = residents.at(it->id).offset;
                this->copy_tasks.push(*it);
                ++copies_pending;
                it = waiting_copies.erase(it);
                progress = true;
            } else ++it;
        }
        auto grant = grants.find(current_msn);
        if (!transfer_active && grant != grants.end()) {
            const auto &message = grant->second;
            bool send = this->rank == message[2];
            size_t tensor = message[1];
            this->transfer_tasks.push({tensor, residents.at(tensor).offset,
                static_cast<int>(send ? message[3] : message[2]), send, current_msn});
            grants.erase(grant);
            transfer_active = true;
            progress = true;
        }
        if (_env_debug()) this->cuda_statistics.observe({waiting_copies.size(), copies_pending + transfer_active});
        if (delivered == expected && residents.empty()) {
            this->cuda_done = true;
            return;
        }
        if (!progress) std::this_thread::yield();
    }
}

void Loader::run_loader() {
    std::unique_ptr<TensorTaskPool> tasks;
    std::unique_ptr<MessageSequencer> sequencer;
    if (this->rank == 0) {
        tasks = std::make_unique<TensorTaskPool>(this->tensors, this->world_size);
        sequencer = std::make_unique<MessageSequencer>(this->world_size);
    }
    std::deque<ControlMessage> local;
    std::set<int> done_ranks;
    bool sent_done = false;
    auto send = [&](int rank, ControlMessage message) {
        if (rank == this->rank) local.push_back(message);
        else this->outgoing.push({rank, message});
    };
    send(0, {Claim, 0, this->rank, 0, 0, 0, 0, 0, 0});
    while (!this->stopping && !this->failed) {
        bool progress = false;
        ControlMessage message;
        while (this->incoming.pop(message)) local.push_back(message);
        RoutedMessage outgoing;
        while (this->cuda_control.pop(outgoing)) send(outgoing.rank, outgoing.message);
        size_t id;
        if (this->io_accepted.pop(id)) {
            send(0, {Claim, 0, this->rank, 0, 0, 0, 0, 0, 0});
            progress = true;
        }
        while (!local.empty()) {
            message = local.front(); local.pop_front();
            switch (message[0]) {
                case Claim:
                    if (this->rank != 0) throw std::logic_error("claim sent to non-coordinator");
                    send(message[2], {Claimed, tasks->claim(message[2]), 0, message[2], 0, 0, 0, 0, 0});
                    break;
                case Claimed:
                    if (message[1] < 0) this->claims_done = true;
                    else {
                        ++this->claimed_count;
                        this->io_tasks.push(message[1]);
                    }
                    break;
                case SequenceRequest: {
                    if (this->rank != 0) throw std::logic_error("MSN request sent to non-coordinator");
                    auto msn = sequencer->allocate(message[2], message[3]);
                    message[0] = SequenceGrant;
                    message[6] = msn.source; message[7] = msn.destination; message[8] = msn.global;
                    send(message[2], message);
                    send(message[3], message);
                    break;
                }
                case Offer: case SequenceGrant:
                    this->cuda_messages.push(message);
                    break;
                case RankDone:
                    done_ranks.insert(message[2]);
                    if (done_ranks.size() == static_cast<size_t>(this->world_size))
                        for (int rank = 0; rank < this->world_size; ++rank)
                            send(rank, {Finished, 0, 0, 0, 0, 0, 0, 0, 0});
                    break;
                case Finished:
                    this->finished = true;
                    return;
                case Failed:
                    this->fail("Distributed tensor loading failed on rank " + std::to_string(message[2]));
                    break;
                default: throw std::logic_error("unknown loader control message");
            }
            progress = true;
        }
        if (!sent_done && this->io_done && this->cuda_done) {
            send(0, {RankDone, 0, this->rank, 0, 0, 0, 0, 0, 0});
            sent_done = true;
            progress = true;
        }
        if (!progress) std::this_thread::yield();
    }
    if (this->failed)
        for (int rank = 0; rank < this->world_size; ++rank)
            if (rank != this->rank) this->outgoing.push({rank, {Failed, 0, this->rank, 0, 0, 0, 0, 0, 0}});
    this->finished = true;
}

} // namespace instanttensor
