#pragma once

#include <instant_tensor/io/context.hpp>
#include <instant_tensor/pipeline/channel.hpp>
#include <instant_tensor/pipeline/scheduling.hpp>
#include <array>
#include <mutex>

namespace instanttensor {

enum class TransferBackend { NCCL_TWO_SIDED = 1, NCCL_ONE_SIDED };

// Ranks are communicator-local, never global IDs. The Python bridge serializes
// these named fields as nine int64 values; pipeline code never indexes a record.
enum ControlKind {
    TENSOR_CLAIM_REQUEST = 1, TENSOR_CLAIM_RESPONSE,
    TRANSFER_REQUEST, TRANSFER_MSN_REQUEST, TRANSFER_MSN_GRANT,
    RANK_DONE, FINISHED, FAILED, SHUTDOWN, TRANSFER_READY, TRANSFER_WRITTEN
};
struct ControlMessage {
    int64_t kind, tensor_id, source_rank, destination_rank, origin_rank, buffer_phase;
    int64_t source_msn, destination_msn, global_msn;
    // READY and WRITTEN reuse the unused MSN slots on the wire.
    int64_t peer_sequence = 0, destination_offset = 0;
    bool uses_peer_fields() const {
        return this->kind == TRANSFER_READY || this->kind == TRANSFER_WRITTEN;
    }
};
struct RoutedControlMessage { int peer_rank; ControlMessage message; };

struct UserReadyTensor { size_t tensor_id; void *data; size_t size; };
// Staging is host memory for ordinary IO, device memory for cuFile/FGDS.
struct StagingCopyTask { size_t tensor_id; size_t staging_offset; size_t device_offset; };
struct RankTransferTask {
    size_t tensor_id, device_offset;
    int peer_rank;
    bool is_send;
    int64_t operation_id; // Local MSN for two-sided, trace correlation only for one-sided.
    int64_t peer_sequence = 0;
    size_t destination_offset = 0;
};

class Loader {
public:
    Loader(const vector<string>& filenames, int device, int rank, int world_size,
                 size_t communicator, size_t staging_size, size_t device_buffer_size,
                 size_t aligned_maximum_tensor_size, size_t chunk_size, size_t io_depth,
                 int backend, vector<TensorInfo> tensors, bool trace_enabled = false,
                 TransferBackend transfer_backend = TransferBackend::NCCL_TWO_SIDED);
    ~Loader();
    void register_transfer_window();
    void cancel_open();
    UserReadyTensor next();
    void release(size_t tensor_id);
    void close();
    // Python Gloo workers bridge these two queues; all scheduling remains native.
    std::optional<RoutedControlMessage> take_control();
    void receive_control(ControlMessage message);
    void fail(const string& message);
    void check_error();
    size_t storage_reads() const { return this->storage_read_tensor_count.load(); }
    unique_ptr<tracing::Recorder> take_trace();
    int device() const { return this->io_context.device_idx; }

private:
    static constexpr size_t copy_depth = 2;
    static constexpr size_t copy_slice_size = 16 << 20;
    static constexpr int64_t transfer_depth = 2;

    unique_ptr<tracing::Recorder> recorder;
    IOContext io_context;
    vector<TensorInfo> tensors;
    int rank, world_size;
    ncclComm_t communicator;
    TransferBackend transfer_backend;
    ncclWindow_t transfer_window = nullptr;
    bool one_sided() const {
        return this->world_size > 1 && this->transfer_backend == TransferBackend::NCCL_ONE_SIDED;
    }
    size_t staging_size, device_buffer_size, aligned_maximum_tensor_size;
    void *staging_allocation = nullptr, *device_allocation = nullptr, *final_device_buffer = nullptr;
    bool uses_host_staging = true;
    bool cleaned = false;
    QueueStatistics<1> io_statistics;
    QueueStatistics<2> cuda_statistics;
    bool host_staging_registered = false, backend_buffer_initialized = false, files_open = false;
    std::thread coordinator_thread, storage_io_thread, device_manager_thread, staging_to_device_copy_thread, p2p_transfer_thread;
    std::atomic<bool> user_close_requested{false}, pipeline_failed{false}, distributed_loading_finished{false}, worker_stop_requested{false};
    std::atomic<bool> storage_claims_exhausted{false}, storage_io_drained{false}, device_tensors_drained{false};
    std::atomic<size_t> storage_read_tensor_count{0};
    std::mutex pipeline_error_mutex;
    std::exception_ptr pipeline_error;
    Channel<RoutedControlMessage> control_send_queue;
    Channel<RoutedControlMessage> scheduler_to_loader;
    Channel<ControlMessage> control_recv_queue;
    Channel<ControlMessage> loader_to_device_manager_control;
    Channel<size_t> loader_to_io_tensor_requests;
    Channel<size_t> io_to_loader_accepted_tensors;
    Channel<size_t> staging_copy_to_io_buffer_releases;
    Channel<size_t> user_released_tensors;
    Channel<StagingCopyTask> io_completion_queue;
    Channel<StagingCopyTask> S2D_submission_queue;
    Channel<StagingCopyTask> S2D_completion_queue;
    Channel<RankTransferTask> transfer_send_recv_queue;
    Channel<RankTransferTask> transfer_send_queue;
    Channel<RankTransferTask> transfer_recv_queue;
    Channel<RankTransferTask> transfer_completion_queue;
    Channel<UserReadyTensor> user_ready_tensors;

    int tensor_claim_rank() const { return 0; }
    int msn_allocator_rank() const { return this->world_size - 1; }
    void run_coordinator();
    void run_storage_io();
    void run_device_manager();
    void run_staging_to_device_copy();
    void run_p2p_transfer();
    void record_error(std::exception_ptr error);
    void init_buffer();
    void destroy_buffer();
    void init_threads();
    void destroy_threads();
    void open_files();
    void close_files();
    std::thread start_worker_thread(void (Loader::*body)(), bool uses_cuda);
};

void cleanup();

} // namespace instanttensor
