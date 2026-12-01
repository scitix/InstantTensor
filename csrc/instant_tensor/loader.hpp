#pragma once

#include <instant_tensor/io/context.hpp>
#include <instant_tensor/pipeline/channel.hpp>
#include <instant_tensor/pipeline/scheduling.hpp>
#include <array>
#include <mutex>

namespace instanttensor {

// Ranks are communicator-local, never global IDs. The Python bridge serializes
// these named fields as nine int64 values; pipeline code never indexes a record.
enum ControlKind { Claim=1, Claimed, Offer, SequenceRequest, SequenceGrant, RankDone, Finished, Failed, Shutdown };
struct ControlMessage {
    int64_t kind, tensor_id, source_rank, destination_rank, origin_rank, buffer_phase;
    int64_t source_msn, destination_msn, global_msn;
};
struct RoutedControlMessage { int peer_rank; ControlMessage message; };

struct UserReadyTensor { size_t tensor_id; void *data; size_t size; };
// Staging is host memory for ordinary IO, device memory for cuFile/FGDS.
struct StagingCopyTask { size_t tensor_id; size_t staging_offset; size_t device_offset; };
struct RankTransferTask {
    size_t tensor_id, device_offset;
    int peer_rank;
    bool is_send;
    int64_t local_msn;
};

class Loader {
public:
    Loader(const vector<string>& filenames, int device, int rank, int world_size,
                 size_t communicator, size_t staging_size, size_t device_buffer_size,
                 size_t aligned_maximum_tensor_size, size_t chunk_size, size_t io_depth,
                 int backend, vector<TensorInfo> tensors);
    ~Loader();
    UserReadyTensor next();
    void release(size_t tensor_id);
    void close();
    // Python Gloo workers bridge these two queues; all scheduling remains native.
    std::optional<RoutedControlMessage> take_control();
    void receive_control(ControlMessage message);
    void fail(const string& message);
    void check_error();
    size_t storage_reads() const { return this->storage_read_tensor_count.load(); }
    int device() const { return this->io_context.device_idx; }

private:
    IOContext io_context;
    vector<TensorInfo> tensors;
    int rank, world_size;
    ncclComm_t communicator;
    size_t staging_size, device_buffer_size, aligned_maximum_tensor_size;
    void *staging_allocation = nullptr, *device_allocation = nullptr, *final_device_buffer = nullptr;
    bool uses_host_staging = true;
    bool cleaned = false;
    QueueStatistics<1> io_statistics;
    QueueStatistics<2> cuda_statistics;
    bool host_staging_registered = false, backend_buffer_initialized = false, files_open = false;
    std::thread task_scheduler_thread, storage_io_thread, device_scheduler_thread, staging_copy_thread, nccl_transfer_thread;
    std::atomic<bool> user_close_requested{false}, pipeline_failed{false}, distributed_loading_finished{false}, worker_stop_requested{false};
    std::atomic<bool> storage_claims_exhausted{false}, storage_io_drained{false}, device_tensors_drained{false};
    std::atomic<size_t> storage_read_tensor_count{0};
    std::mutex pipeline_error_mutex;
    std::exception_ptr pipeline_error;
    Channel<RoutedControlMessage> loader_to_transport_control;
    Channel<RoutedControlMessage> device_scheduler_to_loader_control;
    Channel<ControlMessage> transport_to_loader_control;
    Channel<ControlMessage> loader_to_device_scheduler_control;
    Channel<size_t> loader_to_io_tensor_requests;
    Channel<size_t> io_to_loader_accepted_tensors;
    Channel<size_t> staging_copy_to_io_buffer_releases;
    Channel<size_t> user_to_device_scheduler_releases;
    Channel<StagingCopyTask> io_to_device_scheduler_ready_tensors;
    Channel<StagingCopyTask> device_scheduler_to_staging_copy_tasks;
    Channel<StagingCopyTask> staging_copy_to_device_scheduler_completions;
    Channel<RankTransferTask> device_scheduler_to_nccl_transfer_tasks;
    Channel<RankTransferTask> nccl_transfer_to_device_scheduler_completions;
    Channel<UserReadyTensor> user_ready_tensors;

    void run_task_scheduler();
    void run_storage_io();
    void run_device_scheduler();
    void run_staging_to_device_copy();
    void run_rank_to_rank_transfer();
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
