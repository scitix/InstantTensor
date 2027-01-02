#pragma once

#include <instant_tensor/io/context.hpp>
#include <instant_tensor/pipeline/channel.hpp>
#include <instant_tensor/pipeline/tcp_transport.hpp>
#include <instant_tensor/pipeline/scheduling.hpp>
#include <instant_tensor/pipeline/transfer_topology.hpp>
#include <array>
#include <mutex>

namespace instanttensor {

enum class TransferBackend { NCCL_TWO_SIDED = 1, NCCL_ONE_SIDED };
string nccl_one_sided_unavailable_reason(size_t communicator);

struct TCPBootstrap {
    int listener_fd = -1; // Borrowed from Python until Loader::close() joins the TCP worker.
    int64_t magic = 0;
    vector<TCPEndpoint> endpoints;
    std::function<void()> abort;
};

struct UserReadyTensor { size_t tensor_id; void *data; size_t size; };
// Staging is host memory for ordinary IO, device memory for cuFile/FGDS.
struct StagingCopyTask { size_t tensor_id; size_t logical_staging_offset; size_t device_offset; };
struct RankTransferTask {
    size_t tensor_id, device_offset;
    int peer_rank;
    bool is_send;
    int comm_index;
    int64_t operation_id; // Local MSN for two-sided, trace correlation only for one-sided.
    int64_t peer_sequence = 0;
    size_t destination_offset = 0;
};

class Loader {
public:
    Loader(const vector<string>& filenames, int device, int rank, vector<int> node_id_by_rank,
                 size_t communicator, size_t staging_size, size_t device_buffer_size,
                 size_t aligned_max_fused_tensor_size, size_t chunk_size, size_t io_depth,
                 int backend, vector<FusedTensor> fused_tensors, bool trace_enabled = false,
                 TransferBackend transfer_backend = TransferBackend::NCCL_TWO_SIDED,
                 TransferPolicy transfer_policy = TransferPolicy::MEMORY_FIRST,
                 TCPBootstrap tcp = {}, bool enable_comm_split = true);
    ~Loader();
    UserReadyTensor next();
    void release(size_t tensor_id);
    void request_close() { this->user_close_requested = true; }
    void close();
    const vector<int> &connected_peers() const {
        if (!this->cleaned) throw std::logic_error("TCP peers are available after close");
        return this->tcp_peers;
    }
    bool communicator_aborted() const { return this->aborted.load(); }
    void fail(const string& message);
    void check_error();
    size_t storage_reads() const { return this->storage_read_tensor_count.load(); }
    size_t num_comm() const { return this->world_size > 1 ? this->communicators.size() : 0; }
    unique_ptr<tracing::Recorder> take_trace();
    int device() const { return this->io_context.device_idx; }

private:
    friend class MockControlTransport;

    unique_ptr<tracing::Recorder> recorder;
    IOContext io_context;
    vector<FusedTensor> fused_tensors;
    vector<size_t> fused_id_by_tensor_id;
    int rank, world_size;
    const vector<int> node_id_by_rank; // Indexed by process-group rank.
    // Slot zero is borrowed from PyTorch. Only the split communicators are owned.
    vector<ncclComm_t> communicators;
    size_t num_split_communicators = 0;
    void init_communicators(bool enable_comm_split);
    void destroy_communicators();
    TransferBackend transfer_backend;
    TransferPolicy transfer_policy;
    ncclWindow_t transfer_window = nullptr;
    std::atomic<bool> transfer_window_ready{false};
    void register_transfer_window(cudaStream_t stream, cudaEvent_t initialized);
    bool one_sided() const {
        return this->world_size > 1 && this->transfer_backend == TransferBackend::NCCL_ONE_SIDED;
    }
    size_t device_buffer_size, aligned_max_fused_tensor_size;
    void *device_staging_allocation = nullptr, *device_allocation = nullptr, *final_device_buffer = nullptr;
    bool uses_host_staging = true;
    bool cleaned = false;
    QueueStatistics<1> io_statistics;
    QueueStatistics<2> cuda_statistics;
    bool backend_buffer_initialized = false, files_open = false;
    std::thread coordinator_thread, storage_io_thread, device_manager_thread, staging_to_device_copy_thread, p2p_transfer_thread;
    std::thread tcp_thread;
    vector<int> tcp_peers;
    std::atomic<bool> aborted{false};
    string communicator_error;
    std::atomic<bool> user_close_requested{false}, pipeline_failed{false}, distributed_loading_finished{false}, worker_stop_requested{false};
    std::atomic<bool> storage_io_drained{false}, device_tensors_drained{false};
    std::atomic<size_t> storage_read_tensor_count{0};
    std::mutex pipeline_error_mutex;
    std::exception_ptr pipeline_error;
    ControlOutbox control_send_queue;
    Channel<RoutedControlMessage> scheduler_to_loader;
    Channel<ControlMessage> control_recv_queue;
    Channel<ControlMessage> loader_to_device_manager_control;
    Channel<size_t> io_to_coordinator_claim_requests;
    Channel<vector<int64_t>> coordinator_to_io_claim_batches;
    Channel<size_t> staging_released_io_buffers;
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
    void finish_control();
    void run_coordinator();
    void run_storage_io();
    void run_device_manager();
    void run_staging_to_device_copy();
    void run_tcp(TCPBootstrap tcp);
    void run_p2p_transfer();
    void record_error(std::exception_ptr error);
    void init_tcp(TCPBootstrap tcp);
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
