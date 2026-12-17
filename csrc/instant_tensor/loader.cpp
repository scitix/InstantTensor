#include <instant_tensor/loader.hpp>
#include <cerrno>
#include <cstring>
#include <mutex>

namespace instanttensor {
namespace {

size_t rank_logical_size(
    size_t chunk_size, size_t rank_offset, size_t padded_rank_size) {
    return chunk_size > rank_offset
        ? std::min(chunk_size - rank_offset, padded_rank_size)
        : 0;
}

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
    HostBufferCacheEntry get(size_t size, size_t alignment = 1) {
        std::lock_guard<std::mutex> lock(this->mutex);
        for(size_t i = 0; i < this->cached_host_buffers.size(); i++) {
            if (this->cached_host_buffers[i].size >= size &&
                reinterpret_cast<uintptr_t>(this->cached_host_buffers[i].ptr) % alignment == 0) {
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

int Loader::next_loader_task_id() {
    int request_id = this->loader_task_id;
    this->loader_task_id = static_cast<int>((static_cast<unsigned int>(request_id) + 1U) & 0x7fffffffU);
    return request_id;
}

Loader::Loader(unique_ptr<SPSCQueue<RPCRequest>> input_queue, std::shared_ptr<SPSCQueue<RPCResponse>> output_queue) {
    this->input_queue = std::move(input_queue);
    this->output_queue = std::move(output_queue);
}

void Loader::init_buffer() {
    this->world_chunk_alignment = this->rank_alignment * this->world_size;
    if(this->rank_chunk_size % this->rank_alignment != 0) {
        size_t new_chunk_size = ROUND_UP(this->rank_chunk_size, this->rank_alignment);
        if (new_chunk_size > MAX_CHUNK_SIZE)
            throw std::invalid_argument("chunk_size exceeds the read limit after sector alignment");
        debug_log("Enlarge rank_chunk_size from %zu to %zu to align to %zu", this->rank_chunk_size, new_chunk_size, this->rank_alignment);
        this->rank_chunk_size = new_chunk_size;
    }
    this->world_chunk_size = this->rank_chunk_size * this->world_size;

    if (is_iocp_backend(this->backend) && !this->is_cpu()) {
        // Size the pinned queue using the actual sector-aligned reads.
        size_t windows = DIV_CEIL(this->buffer_size, this->rank_chunk_size);
        this->io_depth = min(this->io_depth, max(windows, size_t{1}));
    }
    size_t inflight_device_buffer_size = required_buffer_size_for_io(
        this->rank_chunk_size, this->io_depth, this->world_size);
    if (!is_iocp_backend(this->backend) && this->buffer_size < inflight_device_buffer_size)
        this->buffer_size = inflight_device_buffer_size;

    // At most first_tensor_alignment bytes are padded both before and after the chunk
    // At most rank_alignment bytes are padded before a chunk if the previous chunk's size < world_chunk_size
    // At most world_chunk_alignment bytes are padded after a chunk if its size < world_chunk_size
    // For three tensors, these paddings exist at most 3 times
    size_t padded_size = 3 * (this->first_tensor_alignment + this->rank_alignment + this->world_chunk_alignment); // can be any value that >= 0
    size_t alignment = max(PAGE_SIZE, this->rank_alignment);
    if (this->buffer_size > SIZE_MAX - padded_size - alignment) {
        throw std::invalid_argument("buffer_size is too large");
    }
    this->buffer_size += padded_size;

    size_t alloc_size = this->buffer_size + alignment - 1;
    if (this->is_cpu()) {
        this->device_buffer_raw = std::malloc(alloc_size);
        if (!this->device_buffer_raw) throw std::bad_alloc();
    } else {
        CUDA_CHECK(cudaMalloc(&this->device_buffer_raw, alloc_size));
    }
    uintptr_t raw_addr = reinterpret_cast<uintptr_t>(this->device_buffer_raw);
    uintptr_t aligned_addr = ROUND_UP(raw_addr, (uintptr_t)alignment);
    this->device_buffer = reinterpret_cast<void*>(aligned_addr);
    debug_log("device_buffer_raw=%p, aligned device_buffer=%p, buffer_size=%zu",
              this->device_buffer_raw, this->device_buffer, this->buffer_size);

    if (this->io_backend->needs_host_buffer()) {
        size_t inflight_host_buffer_size = this->io_depth * this->rank_chunk_size;
        size_t host_buffer_size = ROUND_UP(inflight_host_buffer_size, alignment);
        this->host_buffer_entry = host_buffer_cache->get(host_buffer_size, alignment);
        if (this->host_buffer_entry.ptr == NULL) {
            // aligned_alloc + cudaHostRegister is faster than cudaHostAlloc
#ifdef _WIN32
            auto release = [](void *ptr) { _aligned_free(ptr); };
            void *ptr = _aligned_malloc(host_buffer_size, alignment);
#else
            auto release = [](void *ptr) { free(ptr); };
            void *ptr = aligned_alloc(this->rank_alignment, host_buffer_size);
#endif
            if (ptr == NULL) {
                throw std::runtime_error("Failed to allocate host buffer: " + std::string(strerror(errno)));
            }

            // NOTE: cudaHostRegisterReadOnly is not used since the host buffer is writable for the CPU
            auto status = cudaHostRegister(ptr, host_buffer_size, this->cuda_host_register_flags);
            if (status != cudaSuccess) {
                release(ptr);
                CUDA_CHECK(status);
            }
            this->host_buffer_entry.ptr = ptr;
            this->host_buffer_entry.size = host_buffer_size;
            this->host_buffer_entry.deleter = [release](void *ptr) {
                CUDA_CHECK(cudaHostUnregister(ptr));
                release(ptr);
            };
        }
        this->host_buffer = (char*)this->host_buffer_entry.ptr;
    }

    this->io_backend->init_buffer();
}

void Loader::destroy_buffer() {
    this->io_backend->destroy_buffer();

    // device_buffer is an aligned offset; release the original allocation.
    if (this->device_buffer_raw) {
        if (this->is_cpu()) {
            std::free(this->device_buffer_raw);
        } else {
            CUDA_CHECK(cudaFree(this->device_buffer_raw));
        }
        this->device_buffer_raw = nullptr;
        this->device_buffer = nullptr;
    }
    if (this->host_buffer_entry.ptr) {
        if (_env_cache_buffer()) {
            host_buffer_cache->put(std::move(this->host_buffer_entry));
        }
        else {
            this->host_buffer_entry.deleter(this->host_buffer_entry.ptr);
        }
        this->host_buffer_entry = {nullptr, 0, nullptr};
        this->host_buffer = nullptr;
    }
}

void Loader::init_threads() {
    this->io_backend->init_threads();
    if (!this->io_thread) {
        this->io_thread = std::make_unique<IOExecutor>(
            [this](auto &completed) { this->io_backend->poll(completed); },
            [this]() { this->io_backend->abort(); },
            _env_debug() ? &this->io_stats : nullptr);
    }
    if (this->is_cpu()) return;
    if(!this->cuda_executor) {
        this->cuda_executor = std::make_unique<CUDAExecutor>(
            this->device_idx, _env_debug() ? &this->cuda_stats : nullptr);
    }
    if(!this->cuda_stream) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&this->cuda_stream, cudaStreamNonBlocking));
    }
    if(!this->nccl_stream) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&this->nccl_stream, cudaStreamNonBlocking));
    }

    this->cuda_events.resize(this->io_depth);
    for(size_t i = 0; i < this->io_depth; i++) {
        CUDA_CHECK(cudaEventCreateWithFlags(&this->cuda_events[i], cudaEventDisableTiming));
    }

}

void Loader::destroy_threads() {
    if (this->cuda_executor) {
        this->cuda_executor->join();
    }
    if (this->io_thread) {
        this->io_thread->join();
    }
    this->io_backend->destroy_threads();
    for (auto event : this->cuda_events) {
        if (event) CUDA_CHECK(cudaEventDestroy(event));
    }
    this->cuda_events.clear();
    if (this->cuda_stream) {
        CUDA_CHECK(cudaStreamDestroy(this->cuda_stream));
    }
    if (this->nccl_stream) {
        CUDA_CHECK(cudaStreamDestroy(this->nccl_stream));
    }
}

/*
 * Compute: 1) addresses of the tensors in the buffer, 2) each chunk's range, 3) prefetch chunk for each tensor
 */
void Loader::compute_layout(const vector<pair<size_t, size_t>>& tensor_offsets,
                            const vector<bool>& tensor_keep) {// list[(file_index, tensor_offset)]
    if (tensor_offsets.empty()) return;
    // NOTE: One chunk is a group of contiguous tensors, may have left and right non-tensor paddings.
    //       It may correspond to at most three types of storage: file, host buffer, device buffer.
    //       Direct reads use page or sector alignment; buffered IOCP can read exact byte ranges.
    //       The size of the device buffer of a chunk is aligned to world_chunk_alignment for ncclAllGather, and the offset is set to let tensors aligned (see below).
    // NOTE: We set the device buffer offset of the first chunk of a file properly
    //       to let the device buffer offset of the first tensor be aligned to first_tensor_alignment.
    //       Since for any dtype (FP32/FP16/...), first_tensor_alignment % sizeof(dtype) == 0, the first tensor is always dtype-aligned.
    //       Consecutive tensors in current and consecutive chunks are then also dtype-aligned since the tensors
    //       are listed in the order of decreasing dtype size (e.g., FP32->FP16/BF16->FP8/INT8) in safetensors files.
    size_t chunk_file_index = 0;
    size_t chunk_file_offset = 0; // The chunk offset from the beginning of the file, aligned to rank_alignment (typically == PAGE_SIZE)
    size_t chunk_device_buffer_offset = 0;
    size_t current_chunk_size = 0;
    size_t current_chunk_payload_size = 0;

    // Points to the current tensor
    size_t tensor_id = 0;
    // Points to the earliest tensor that is still in the device buffer
    // in_buffer_tensor_id increases with tensor_id and satisfies in_buffer_tensor_id <= tensor_id
    size_t in_buffer_tensor_id = 0;
    // Points to the tensor with the smallest device memory address
    // left_most_tensor_id increases with tensor_id and satisfies in_buffer_tensor_id <= left_most_tensor_id <= tensor_id
    size_t left_most_tensor_id = 0;

    size_t num_files = tensor_offsets[tensor_offsets.size() - 1].first + 1;
    size_t num_tensors = tensor_offsets.size() - num_files; // for each file, num_offsets = num_tensors + 1
    if (!tensor_keep.empty() && tensor_keep.size() != num_tensors) {
        throw std::invalid_argument("tensor_keep must have one entry per tensor");
    }
    this->tensors.resize(tensor_keep.empty() ? num_tensors :
                         std::count(tensor_keep.begin(), tensor_keep.end(), true));
    size_t source_tensor_id = 0;

    auto tensor_device_buffer_offset = [&](size_t tensor_file_offset) -> size_t {
        return tensor_file_offset - chunk_file_offset + chunk_device_buffer_offset;
        // assert(tensor_file_offset - chunk_file_offset == current_chunk_size);
    };

    auto finish_chunk = [&]() {
        // Between reset_chunk_file() and an immediate reset_chunk_buffer_offset(),
        // this can run with only a page prefix and no tensor payload.
        if(current_chunk_payload_size == 0) {
            return;
        }
        // ROUND_UP/DOWN make real effect only at the right most chunk
        this->chunks.push_back(Chunk{current_chunk_size, chunk_file_index, chunk_file_offset, chunk_device_buffer_offset, {}});

        if(chunk_file_offset % this->rank_alignment != 0) {
            throw std::runtime_error("Internal error: Chunk alignment error.");
        }

        // may reread the last file page
        chunk_file_offset += ROUND_DOWN(current_chunk_size, this->rank_alignment);
        chunk_device_buffer_offset += ROUND_UP(current_chunk_size, this->world_chunk_alignment);
        // equals to "current_chunk_size -= ROUND_DOWN(current_chunk_size, this->rank_alignment);""
        current_chunk_size %= this->rank_alignment;
        current_chunk_payload_size = 0;

        chunk_id_t prev_chunk_id = (chunk_id_t)this->chunks.size() - 2;
        while(in_buffer_tensor_id < left_most_tensor_id
            && (this->tensors[in_buffer_tensor_id].size == 0 ||
                this->chunks[this->tensors[in_buffer_tensor_id].first_chunk_id].device_buffer_offset < chunk_device_buffer_offset)) {
            this->tensors[in_buffer_tensor_id].prefetch_chunk_id = prev_chunk_id;
            in_buffer_tensor_id++;
        }
    };
    auto align_chunk = [&](size_t offset) {
        // Unbuffered CPU reads land directly in the ring. Align the read, not the tensor
        // inside it; Windows clones the byte view before reinterpreting its dtype.
        if (this->is_cpu() && this->backend == Backend::IOCP)
            return ROUND_UP(offset, this->rank_alignment);
        return ROUND_UP(offset, this->first_tensor_alignment) +
               this->first_tensor_alignment - current_chunk_size % this->first_tensor_alignment;
    };
    auto reset_chunk_buffer_offset = [&](size_t new_left_most_tensor_id) {
        if(current_chunk_size >= this->rank_alignment) {
            print_and_throw(std::runtime_error("Internal error: Unchunked page detected when resetting chunk buffer offset."));
        }
        chunk_id_t latest_chunk_id = (chunk_id_t)this->chunks.size() - 1;
        while(in_buffer_tensor_id < left_most_tensor_id) {
            this->tensors[in_buffer_tensor_id].prefetch_chunk_id = latest_chunk_id;
            in_buffer_tensor_id++;
        }
        chunk_device_buffer_offset = align_chunk(0);
        left_most_tensor_id = new_left_most_tensor_id;
    };
    auto reset_chunk_file = [&](size_t file_index, size_t file_offset) {
        if(current_chunk_size >= this->rank_alignment) {
            print_and_throw(std::runtime_error("Internal error: Unchunked page detected when resetting chunk file offset."));
        }
        chunk_file_index = file_index;
        chunk_file_offset = ROUND_DOWN(file_offset, this->rank_alignment);
        current_chunk_size = file_offset % this->rank_alignment;
        chunk_device_buffer_offset = align_chunk(chunk_device_buffer_offset);
    };

    reset_chunk_file(tensor_offsets[0].first, tensor_offsets[0].second);

    for (size_t i = 0; i < tensor_offsets.size() - 1; i++) {
        size_t file_index = tensor_offsets[i].first;
        size_t tensor_file_offset = tensor_offsets[i].second;
        size_t next_file_index = tensor_offsets[i + 1].first;
        size_t next_tensor_offset = tensor_offsets[i + 1].second;
        if (file_index != next_file_index) {
            finish_chunk();
            reset_chunk_file(next_file_index, next_tensor_offset);
            continue;
        }
        if (!tensor_keep.empty() && !tensor_keep[source_tensor_id++]) {
            finish_chunk();
            reset_chunk_file(file_index, next_tensor_offset);
            continue;
        }
        if(current_chunk_size != tensor_file_offset - chunk_file_offset) {
            throw std::runtime_error("Internal error: Unchunked file size mismatch.");
        }
        size_t tensor_size = next_tensor_offset - tensor_file_offset;
        if (tensor_size > this->buffer_size) {
            print_and_throw(std::runtime_error("Internal error: Buffer size is smaller than a single tensor size. This should be forbidden by the python frontend."));
        }
        if (chunk_device_buffer_offset + ROUND_UP(current_chunk_size + tensor_size, this->world_chunk_alignment) > this->buffer_size) {
            finish_chunk();
            // place the tensor at the beginning of the buffer
            reset_chunk_buffer_offset(tensor_id);
        }
        // Finish a full chunk before assigning the next tensor's first chunk ID.
        if (current_chunk_size == this->world_chunk_size) {
            finish_chunk();
        }
        chunk_id_t next_chunk_id = static_cast<chunk_id_t>(this->chunks.size());
        // Empty tensors anchor to the previous emitted chunk, or -1 if none exists.
        chunk_id_t first_chunk_id = tensor_size ? next_chunk_id : next_chunk_id - 1;
        size_t _tensor_device_buffer_offset = tensor_device_buffer_offset(tensor_file_offset);
        size_t tensor_size_left = tensor_size;
        while(current_chunk_size + tensor_size_left > this->world_chunk_size) {
            size_t size_add = this->world_chunk_size - current_chunk_size;
            current_chunk_size += size_add;
            current_chunk_payload_size += size_add;
            tensor_size_left -= size_add;
            finish_chunk();
        }
        current_chunk_size += tensor_size_left;
        current_chunk_payload_size += tensor_size_left;
        chunk_id_t last_chunk_id = tensor_size ? static_cast<chunk_id_t>(this->chunks.size()) : first_chunk_id;
        this->tensors[tensor_id] = TensorMetadate{tensor_size, file_index, tensor_file_offset, _tensor_device_buffer_offset, first_chunk_id, last_chunk_id, 0};

        tensor_id ++;
    }
    finish_chunk();
    // set prefetch_chunk_id of the remaining second-to-last layer tensors to the last chunk
    reset_chunk_buffer_offset(tensor_id);
    // set prefetch_chunk_id of all last layer tensors to the last chunk
    reset_chunk_buffer_offset(tensor_id);

    // // for debugging. Uncomment to print the layout of the tensors and chunks
    // if(this->rank == 0) {
    //     size_t min_alignment = this->tensors[0].file_offset & -this->tensors[0].file_offset;
    //     for(size_t i = 0; i < this->tensors.size(); i++) {
    //         min_alignment = std::min(min_alignment, this->tensors[i].file_offset & -this->tensors[i].file_offset);
    //     }
    //     fprintf(stderr, "min_alignment = %zu\n", min_alignment);
    //     for(size_t i = 0; i < this->tensors.size(); i++) {
    //         fprintf(stderr, "tensor %zu: size = %zu, file_index = %zu, file_offset = %zu, buffer_offset = %zu, last_chunk_id = %zu, prefetch_chunk_id = %zu\n", 
    //             i, this->tensors[i].size, this->tensors[i].file_index, this->tensors[i].file_offset, this->tensors[i].device_buffer_offset, this->tensors[i].last_chunk_id, this->tensors[i].prefetch_chunk_id);
    //     }
    //     for(size_t i = 0; i < this->chunks.size(); i++) {
    //         fprintf(stderr, "chunk %zu: size = %zu, file_index = %zu, file_offset = %zu, buffer_offset = %zu, file_page = %zu-%zu, buffer_page = %zu-%zu\n", 
    //             i, this->chunks[i].size, this->chunks[i].file_index, this->chunks[i].file_offset, this->chunks[i].device_buffer_offset,
    //             this->chunks[i].file_offset / PAGE_SIZE, (this->chunks[i].file_offset + this->chunks[i].size - 1) / PAGE_SIZE,
    //             this->chunks[i].device_buffer_offset / PAGE_SIZE, (this->chunks[i].device_buffer_offset + this->chunks[i].size - 1) / PAGE_SIZE
    //         );
    //     }
    // }
}

void Loader::open(OpenArgs args) {
    this->file_info.resize(args.filenames.size());
    for(size_t i = 0; i < args.filenames.size(); i++) {
        this->file_info[i].filename = args.filenames[i];
    }
    this->device_idx = args.device_idx;
    this->group_communicator = args.group_communicator;
    this->rank = args.rank;
    this->world_size = args.world_size;
    this->buffer_size = args.buffer_size;
    this->rank_chunk_size = args.chunk_size;
    this->concurrency = args.concurrency;
    this->io_depth = args.io_depth;
    this->backend = args.backend;
    this->io_backend = make_io_backend(this->backend, *this);

    if(this->rank_chunk_size == 0) {
        print_and_throw(std::invalid_argument("chunk_size must be greater than zero"));
    }
    if(this->rank_chunk_size > MAX_CHUNK_SIZE || ROUND_UP(this->rank_chunk_size, IO_ALIGNMENT) > MAX_CHUNK_SIZE) {
        print_and_throw(std::invalid_argument(
            "chunk_size must be no greater than " + std::to_string(MAX_CHUNK_SIZE) +
            " bytes after page alignment"));
    }
    this->io_backend->validate_config();
    if(this->io_depth == 0 || this->io_depth > MAX_IO_DEPTH) {
        print_and_throw(std::invalid_argument(
            "io_depth must be between 1 and " + std::to_string(MAX_IO_DEPTH)));
    }

    if (this->world_size > 1 && this->group_communicator == NULL) {
        print_and_throw(std::runtime_error("Internal error: A communicatior should be provided if world_size > 1"));
    }
    if (this->world_size == 1 && this->group_communicator != NULL) {
        print_and_throw(std::runtime_error("Internal error: A communicatior should not be provided if world_size == 1"));
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    if (!this->is_cpu()) CUDA_CHECK(cudaSetDevice(this->device_idx));
    auto t1 = std::chrono::high_resolution_clock::now();

    // this->init_comm();
    auto t2 = std::chrono::high_resolution_clock::now();
    this->io_backend->open_files(); // Context and files must be ready before buffers and threads.
    if (is_iocp_backend(this->backend)) {
        size_t file_count = 0, previous = 0;
        for (auto [index, offset] : args.tensor_offsets) {
            if (index == file_count) {
                ++file_count;
                previous = 0;
            }
            if (index >= this->file_info.size() || index + 1 != file_count ||
                offset < previous || offset > static_cast<size_t>(this->file_info[index].size)) {
                throw std::invalid_argument("Tensor range is outside the file or out of order");
            }
            previous = offset;
        }
        if (file_count != this->file_info.size()) {
            throw std::invalid_argument("Missing tensor offsets for a file");
        }
        this->rank_chunk_size = min(this->rank_chunk_size, max(this->buffer_size, size_t{1}));
    }
    auto t3 = std::chrono::high_resolution_clock::now();
    this->init_buffer();
    auto t4 = std::chrono::high_resolution_clock::now();
    this->init_threads();
    auto t5 = std::chrono::high_resolution_clock::now();
    this->compute_layout(args.tensor_offsets, args.tensor_keep);
    auto t6 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> d1 = t1 - t0;
    std::chrono::duration<double> d2 = t2 - t1;
    std::chrono::duration<double> d3 = t3 - t2;
    std::chrono::duration<double> d4 = t4 - t3;
    std::chrono::duration<double> d5 = t5 - t4;
    std::chrono::duration<double> d6 = t6 - t5;
    if(_env_debug()) {
        debug_log("Config: rank=%d/%d, backend=%s, concurrency=%zu, device_buffer_size=%zu, host_buffer_size=%zu, chunk_size=%zu, io_depth=%zu, device=%d, communicator=%p",
            this->rank, this->world_size, backend_to_string(this->backend).c_str(), this->concurrency, this->buffer_size, this->host_buffer_entry.size, this->rank_chunk_size, this->io_depth, this->device_idx, (void*)(this->group_communicator));
        debug_log("Open time: device=%f, comm=%f, file=%f, buffer=%f, threads=%f, layout=%f", d1.count(), d2.count(), d3.count(), d4.count(), d5.count(), d6.count());
    }
}

void Loader::close(CloseArgs args) {
    this->stop = true;
    if (!this->io_backend) return; // Backend construction may have rejected open.
    auto t0 = std::chrono::high_resolution_clock::now();
    this->destroy_threads();
    auto t1 = std::chrono::high_resolution_clock::now();
    this->destroy_buffer();
    auto t2 = std::chrono::high_resolution_clock::now();
    this->io_backend->close_files();
    auto t3 = std::chrono::high_resolution_clock::now();
    // this->destroy_comm();
    auto t4 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> d1 = t1 - t0;
    std::chrono::duration<double> d2 = t2 - t1;
    std::chrono::duration<double> d3 = t3 - t2;
    std::chrono::duration<double> d4 = t4 - t3;
    if(_env_debug()) {
        debug_log("Close time: threads=%f, buffer=%f, file=%f, comm=%f", d1.count(), d2.count(), d3.count(), d4.count());
        auto counts = this->cuda_stats.average_stage_counts();
        debug_log("Average queue depth: IO=%.3f, IO_READY=%.3f, CUDA=%.3f",
            this->io_stats.average_active_tasks(), counts[0], counts[1]);
    }
}

void Loader::set_fatal_error(std::exception_ptr error) {
    if (!this->fatal_error) {
        this->fatal_error = std::move(error);
    }
}

void Loader::rethrow_fatal_error() const {
    if (this->fatal_error) {
        std::rethrow_exception(this->fatal_error);
    }
}

void Loader::post_read_chunk() {
    this->chunk_reading.store(this->chunk_reading.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
    chunk_id_t chunk_id = this->chunk_reading.load(std::memory_order_relaxed);
    Chunk &chunk = this->chunks[chunk_id];

    // only the right most chunks of files and of buffers may not be aligned and need padding
    size_t padded_world_chunk_size = ROUND_UP(chunk.size, this->world_chunk_alignment);
    size_t padded_rank_size = padded_world_chunk_size / this->world_size;
    size_t rank_offset = padded_rank_size * this->rank;
    size_t rank_size = rank_logical_size(chunk.size, rank_offset, padded_rank_size);
    size_t window_idx = chunk_id % this->io_depth;
    size_t window_offset = window_idx * this->rank_chunk_size;
    void *rank_dst = (char*)this->device_buffer + chunk.device_buffer_offset + rank_offset;
    void *all_dst = (char*)this->device_buffer + chunk.device_buffer_offset;

    cudaEvent_t event = this->is_cpu() ? nullptr : this->cuda_events[window_idx];

    chunk_id_t wait_chunk_id = max(
        chunk_id - (chunk_id_t)MAX_IO_DEPTH,
        chunk_id - (chunk_id_t)this->io_depth);
    if(wait_chunk_id >= 0) {
        // wait for the SingleThreadTaskExecutor to be available to post tasks
        // and wait for existing usage of host_buffer
        this->wait_read_chunk(wait_chunk_id);
    }

    // if(_env_debug()) {
    //     if (this->rank == 0 && this->prev_file_index != chunk.file_index) {
    //         this->prev_file_index = chunk.file_index;
    //         fprintf(stderr, "file_index = %zu\n", chunk.file_index);
    //     }
    // }

    FileInfo &f = this->file_info[chunk.file_index];
    chunk.io_state.rank_size = rank_size;
    chunk.io_state.rank_file_offset = chunk.file_offset + rank_offset;
    chunk.io_state.window_offset = window_offset;
    ChunkIOParams params{chunk_id, chunk, f, window_idx, rank_dst, all_dst, event};

    IORequest io_request = this->io_backend->post_read_chunk(params);
    if (this->is_cpu()) return;  // IOCP reads directly into the CPU tensor ring.

    bool loaded_to_device = io_request.loaded_to_device;
    auto launch = [this, loaded_to_device, rank_dst, window_offset, rank_size,
                   event, padded_rank_size, all_dst]() {
        if (!loaded_to_device) {
            CUDA_CHECK(cudaMemcpyAsync(
                rank_dst, (char*)this->host_buffer + window_offset,
                rank_size, cudaMemcpyHostToDevice, this->cuda_stream));
        }
        CUDA_CHECK(cudaEventRecord(event, this->cuda_stream));
        if (this->world_size > 1) {
            CUDA_CHECK(cudaStreamWaitEvent(this->nccl_stream, event));
            NCCL_CHECK(ncclAllGather(
                rank_dst, all_dst, padded_rank_size, ncclInt8,
                this->group_communicator, this->nccl_stream));
            CUDA_CHECK(cudaEventRecord(event, this->nccl_stream));
        }
    };
    int completion_req_id = this->next_loader_task_id();
    this->cuda_executor->submit(completion_req_id, CUDAOperation{
        io_request, std::move(launch), event});
    ChunkIOState &state = chunk.io_state;
    state.cuda_executor = this->cuda_executor.get();
    state.cuda_request_id = completion_req_id;
}

void Loader::poll_read_chunk() {
    chunk_id_t next_chunck_id = this->chunk_read.load(std::memory_order_relaxed) + 1;
    while(next_chunck_id <= this->chunk_reading.load(std::memory_order_relaxed)) {
        ChunkIOState &state = this->chunks[next_chunck_id].io_state;
        std::any ignored;
        bool ready = state.cuda_executor
            ? state.cuda_executor->try_reap(state.cuda_request_id, ignored)
            : this->io_thread->try_reap(state.io_request_id, ignored);
        if (!ready) {
            break;
        }
        next_chunck_id++;
    }
    this->chunk_read.store(next_chunck_id - 1, std::memory_order_relaxed);
}

void Loader::wait_read_chunk(chunk_id_t chunk_id) {
    chunk_id_t next_chunck_id = this->chunk_read.load(std::memory_order_relaxed) + 1;
    if(chunk_id > this->chunk_reading.load(std::memory_order_relaxed)) {
        print_and_throw(std::runtime_error("Internal error: chunk_id out of range."));
    }
    while(next_chunck_id <= chunk_id) {
        ChunkIOState &state = this->chunks[next_chunck_id].io_state;
        if (state.cuda_executor) {
            state.cuda_executor->reap(state.cuda_request_id);
        } else {
            this->io_thread->reap(state.io_request_id);
        }
        next_chunck_id++;
    }
    this->chunk_read.store(next_chunck_id - 1, std::memory_order_relaxed);
}

void Loader::step() {
    this->post_read_chunk();
    this->poll_read_chunk();
}

bool Loader::can_step() {
    if(this->tensors.size() == 0) { // not opened
        return false;
    }
    if(this->current_tensor_index >= this->tensors.size()) {
        print_and_throw(std::runtime_error("Internal error: current_tensor_index (" + std::to_string(this->current_tensor_index) + ") out of range (" + std::to_string(this->tensors.size()) + ")."));
    }
    TensorMetadate& tensor = this->tensors[this->current_tensor_index];
    chunk_id_t prefetch_chunk_id = tensor.prefetch_chunk_id;

    if(this->chunk_reading.load(std::memory_order_relaxed) > prefetch_chunk_id) {
        print_and_throw(std::runtime_error("Internal error: chunk_reading is greater than prefetch_chunk_id."));
    }
    return this->chunk_reading.load(std::memory_order_relaxed) < prefetch_chunk_id;
}

void Loader::try_step() {
    if(this->can_step()) {
        this->step();
    }
    else {
        this->poll_read_chunk();
    }
}

void Loader::wait_step(chunk_id_t chunk_id) {
    while (this->chunk_read.load(std::memory_order_relaxed) < chunk_id) {
        if(this->can_step()) {
            this->step();
        }
        else {
            this->wait_read_chunk(chunk_id);
        }
    }
}

void* Loader::get_tensor_ptr(GetTensorArgs args) {
    auto index = args.tensor_index;

    if (index >= this->tensors.size()) {
        print_and_throw(std::runtime_error("Internal error: index out of range."));
    }

    if (index < this->current_tensor_index) {
        print_and_throw(std::runtime_error("Should call get_tensor_ptr(key) with keys in order of keys()."));
    }
    if (index > this->current_tensor_index + 1) {
        fprintf(stderr, "WARNING: index jumped from %zu to %zu\n", this->current_tensor_index, index);
    }
    this->current_tensor_index = index;

    TensorMetadate& tensor = this->tensors[this->current_tensor_index];
    if (args.size != tensor.size) {
        throw std::invalid_argument("Tensor size does not match its file range");
    }
    chunk_id_t last_chunk_id = tensor.last_chunk_id;

    this->wait_step(last_chunk_id);

    return (char*)this->device_buffer + this->tensors[index].device_buffer_offset;
}

std::any Loader::dispatch(const RPCRequest &m) {
    switch (m.op) {
        case OPEN:
            this->open(std::any_cast<OpenArgs>(m.args));
            return std::any();
        case CLOSE:
            this->close(std::any_cast<CloseArgs>(m.args));
            return std::any();
        case GET_TENSOR_PTR:
            void* ret = this->get_tensor_ptr(std::any_cast<GetTensorArgs>(m.args));
            return std::any(ret);
    }
    print_and_throw(std::runtime_error("Invalid operation"));
}

void Loader::run() {
    while (!this->stop.load(std::memory_order_relaxed)) {
        bool should_dispatch = false;
        try {
            should_dispatch = this->fatal_error || !this->can_step() || !this->input_queue->empty();
        }
        catch (...) {
            this->set_fatal_error(std::current_exception());
            should_dispatch = true;
        }

        if (should_dispatch) {
            RPCRequest m;
            this->input_queue->pop(m);
            try {
                if (m.op != CLOSE) {
                    this->rethrow_fatal_error(); // throw this to catch
                }
                std::any ret = this->dispatch(m);
                this->output_queue->push(RPCResponse{m.id, std::move(ret)});
            }
            catch (...) {
                auto error = std::current_exception();
                this->set_fatal_error(error);
                this->output_queue->push(RPCResponse{m.id, std::any(error)});
            }
            continue;
        }

        try {
            this->try_step();
        }
        catch (...) {
            this->set_fatal_error(std::current_exception());
        }
    }
}

void run_loader(unique_ptr<SPSCQueue<RPCRequest>> input_queue, std::shared_ptr<SPSCQueue<RPCResponse>> output_queue) {
    try {
        Loader loader(std::move(input_queue), std::move(output_queue));
        loader.run();
    }
    catch (const std::exception &e) {
        fprintf(stderr, "Loader thread exception: %s\n", e.what());
    }
}

} // namespace instanttensor
