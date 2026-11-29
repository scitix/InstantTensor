#pragma once

#include <instant_tensor/io/context.hpp>
#include <instant_tensor/pipeline/channel.hpp>
#include <instant_tensor/pipeline/scheduling.hpp>
#include <array>
#include <mutex>

namespace instanttensor {

// Fixed-size control record; ranks are communicator-local, never global IDs.
// kind, tensor, source, destination, origin, phase, source_msn, destination_msn, global_msn
using ControlMessage = std::array<int64_t, 9>;
enum ControlKind { Claim=1, Claimed, Offer, SequenceRequest, SequenceGrant, RankDone, Finished, Failed, Shutdown };
struct RoutedMessage { int rank; ControlMessage message; };

struct TensorReady { size_t id; void *pointer; size_t size; };
struct CopyJob { size_t id; size_t staging_offset; size_t device_offset; };
struct TransferJob { size_t id; size_t offset; int peer; bool send; int64_t msn; };

class Loader {
public:
    Loader(const vector<string>& filenames, int device, int rank, int world_size,
                 size_t communicator, size_t staging_size, size_t device_size,
                 size_t maximum_tensor_size, size_t chunk_size, size_t io_depth,
                 size_t concurrency, int backend, const vector<std::array<size_t,3>>& tensors,
                 const vector<vector<int>>& demand);
    ~Loader();
    TensorReady next();
    void release(size_t id);
    void close();
    // Python Gloo workers bridge these two queues; all scheduling remains native.
    std::optional<RoutedMessage> take_control();
    void receive_control(ControlMessage message);
    void fail(const string& message);
    void check_error();
    size_t storage_reads() const { return this->claimed_count.load(); }
    int device() const { return this->io_context.device_idx; }

private:
    IOContext io_context;
    vector<TensorInfo> tensors;
    int rank, world_size;
    ncclComm_t communicator;
    size_t staging_size, device_size, maximum_tensor_size;
    void *staging_raw = nullptr, *device_raw = nullptr, *device_buffer = nullptr;
    bool host_staging = true;
    bool cleaned = false;
    QueueStatistics<1> io_statistics;
    QueueStatistics<2> cuda_statistics;
    bool registered_host = false, backend_buffer = false, files_open = false;
    std::thread loader_thread, io_thread, cuda_thread, copy_thread, transfer_thread;
    std::atomic<bool> closing{false}, failed{false}, finished{false}, stopping{false};
    std::atomic<bool> claims_done{false}, io_done{false}, cuda_done{false};
    std::atomic<size_t> claimed_count{0};
    std::mutex error_mutex;
    std::exception_ptr error;
    Channel<RoutedMessage> outgoing, cuda_control;
    Channel<ControlMessage> incoming, cuda_messages;
    Channel<size_t> io_tasks, io_accepted, staging_releases, user_releases;
    Channel<CopyJob> io_ready, copy_tasks, copy_done;
    Channel<TransferJob> transfer_tasks, transfer_done;
    Channel<TensorReady> ready;

    void run_loader();
    void run_io();
    void run_cuda();
    void run_copy();
    void run_transfer();
    void record_error(std::exception_ptr error);
    void cleanup();
    std::thread worker(void (Loader::*body)(), bool cuda);
};

void cleanup();

} // namespace instanttensor
