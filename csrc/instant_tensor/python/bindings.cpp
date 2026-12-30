#include <instant_tensor/loader.hpp>
#include <pybind11/functional.h>
#include <tuple>
#include <linux/magic.h>
#include <sys/vfs.h>
#include <instant_tensor/python/dlpack_utils.hpp>

namespace instanttensor {

bool file_in_memory(const string& filename) {
    struct statfs buf;
    if (statfs(filename.c_str(), &buf)==0) {
        return buf.f_type == TMPFS_MAGIC || buf.f_type == RAMFS_MAGIC;
    }
    return false;
}


BackendStatus backend_status(int backend) {
    Backend backend_enum = static_cast<Backend>(backend);
    if(!is_valid_backend(backend_enum)) {
        return {false, "The requested backend is not recognized.", ""};
    }
    if(backend_enum == Backend::CUFILE) {
        bool available = cufile_available();
        return {
            available,
            available ? "" : "cuFile is not available on this system.",
            "",
        };
    }
    else if(backend_enum == Backend::FGDS) {
        debug_log("call fgds available func");
        bool available = fgds_available();
        return {
            available,
            available ? "" : "fgds is not available on this system.",
            "",
        };
    }
    else if(backend_enum == Backend::URING || backend_enum == Backend::URING_BUFFERED) {
        return uring_status();
    }
    else {
        return {true, "", ""};
    }
}

bool backend_available(int backend) {
    return backend_status(backend).available;
}

} // namespace instanttensor


PYBIND11_MODULE(_C, m) {
    m.doc() = "InstantTensor C++ extension module";
    m.attr("MAX_IO_DEPTH") = pybind11::int_(instanttensor::MAX_IO_DEPTH);
    m.attr("MAX_CHUNK_SIZE") = pybind11::int_(instanttensor::MAX_CHUNK_SIZE);
    m.attr("TENSOR_ALIGNMENT") = pybind11::int_(instanttensor::TENSOR_ALIGNMENT);

    namespace py = pybind11;
    using std::vector;
    using std::string;
    using instanttensor::Loader;
    py::class_<Loader>(m, "Loader", py::release_gil_before_calling_cpp_dtor{})
        .def(py::init([](const vector<string>& filenames, int device, int rank, vector<int> node_id_by_rank,
                        size_t communicator, size_t staging_size, size_t device_buffer_size,
                        size_t aligned_max_io_task_size, size_t chunk_size, size_t io_depth,
                        int backend,
                        vector<std::tuple<size_t, size_t, vector<size_t>>> task_ranges,
                        vector<vector<int>> task_targets, bool trace_enabled, int transfer_backend, int transfer_policy,
                        int listener_fd, int64_t magic, vector<instanttensor::TCPEndpoint> endpoints,
                        std::function<void()> abort) {
            if (node_id_by_rank.size() > 1 && listener_fd < 0) throw std::invalid_argument("Missing TCP listener");
            instanttensor::TCPBootstrap tcp{listener_fd, magic, std::move(endpoints), std::move(abort)};
            if (task_ranges.size() != task_targets.size())
                throw std::invalid_argument("IO tasks and target ranks must have the same length");
            vector<instanttensor::IOTask> tasks;
            tasks.reserve(task_ranges.size());
            for (size_t i = 0; i < task_ranges.size(); ++i) {
                auto &[file_index, file_offset, sizes] = task_ranges[i];
                if (sizes.empty()) throw std::invalid_argument("empty IO task");
                size_t total = 0;
                for (size_t size : sizes) {
                    if (total % instanttensor::TENSOR_ALIGNMENT)
                        throw std::invalid_argument("unaligned tensor within IO task");
                    total += size;
                }
                tasks.push_back({file_index, file_offset, total, std::move(task_targets[i])});
                if (sizes.size() > 1) tasks.back().member_sizes = std::move(sizes);
            }
            return std::make_unique<Loader>(filenames, device, rank, std::move(node_id_by_rank), communicator,
                staging_size, device_buffer_size, aligned_max_io_task_size,
                chunk_size, io_depth, backend, std::move(tasks), trace_enabled,
                static_cast<instanttensor::TransferBackend>(transfer_backend),
                static_cast<instanttensor::TransferPolicy>(transfer_policy), std::move(tcp));
        }), py::call_guard<py::gil_scoped_release>())
        .def("next", [](Loader &loader) {
            instanttensor::UserReadyTensor result;
            { py::gil_scoped_release release; result = loader.next(); }
            return py::make_tuple(result.tensor_id,
                instanttensor::pack_dlpack(reinterpret_cast<uint64_t>(result.data),
                    {static_cast<int64_t>(result.size)}, "int8", loader.device()));
        })
        .def("release", &Loader::release)
        .def("close", &Loader::close, py::call_guard<py::gil_scoped_release>())
        .def("take_trace", [](Loader &loader) {
            auto recorder = loader.take_trace();
            py::dict result;
            auto export_log = [&](const char *name, const instanttensor::tracing::Log &log) {
                py::list records;
                for (const auto &event : log.events) {
                    if (event.transfer_destination >= 0)
                        records.append(py::make_tuple(event.kind, event.tensor_id, event.start, event.end,
                                                      event.arg0, event.arg1, event.arg2, event.transfer_destination));
                    else
                        records.append(py::make_tuple(event.kind, event.tensor_id, event.start,
                                                      event.end, event.arg0, event.arg1, event.arg2));
                }
                result[name] = std::move(records);
            };
            export_log("io", recorder->io);
            export_log("device", recorder->device);
            export_log("coordinator", recorder->coordinator);
            export_log("host_register", recorder->host_register);
            export_log("window_register", recorder->window_register);
            auto export_gpu = [&](const char *name, const std::deque<instanttensor::tracing::GPUOperation> &log) {
                py::list records;
                for (const auto &op : log)
                    records.append(py::make_tuple(op.tensor_id, op.submitted, op.enqueued, op.start,
                                                  op.stop, op.observed, op.arg0, op.arg1));
                result[name] = std::move(records);
            };
            export_gpu("copy", recorder->copy);
            export_gpu("transfer", recorder->transfer);
            // Export JSON arrays directly to avoid a Python object per control packet.
            std::string sent, received;
            {
                py::gil_scoped_release release;
                sent = recorder->control.sent_json();
                received = recorder->control.received_json();
            }
            result["sent"] = std::move(sent);
            result["received"] = std::move(received);
            return result;
        })
        .def("check_error", &Loader::check_error)
        .def("fail", &Loader::fail)
        .def_property_readonly("storage_reads", &Loader::storage_reads)
        .def_property_readonly("connected_peers", &Loader::connected_peers)
        .def_property_readonly("communicator_aborted", &Loader::communicator_aborted);

    m.def("nccl_one_sided_unavailable_reason", &instanttensor::nccl_one_sided_unavailable_reason,
          py::call_guard<py::gil_scoped_release>());
    m.def("transfer_backend_values", []() {
        using instanttensor::TransferBackend;
        py::dict values;
        values["NCCL_TWO_SIDED"] = static_cast<int>(TransferBackend::NCCL_TWO_SIDED);
        values["NCCL_ONE_SIDED"] = static_cast<int>(TransferBackend::NCCL_ONE_SIDED);
        return values;
    });

    m.def("reserved_buffer_count", [](int policy) {
        return instanttensor::reserved_buffer_count(static_cast<instanttensor::TransferPolicy>(policy));
    });
    m.def("transfer_policy_values", []() {
        using instanttensor::TransferPolicy;
        py::dict values;
        values["MEMORY_FIRST"] = static_cast<int>(TransferPolicy::MEMORY_FIRST);
        values["NETWORK_FIRST"] = static_cast<int>(TransferPolicy::NETWORK_FIRST);
        return values;
    });

    m.def("backend_values", []() {
              pybind11::dict values;
              for (auto backend : {
                       instanttensor::Backend::AIO,
                       instanttensor::Backend::AIO_BUFFERED,
                       instanttensor::Backend::URING,
                       instanttensor::Backend::URING_BUFFERED,
                       instanttensor::Backend::CUFILE,
                       instanttensor::Backend::MMAP,
                       instanttensor::Backend::FGDS,
                   }) {
                  values[pybind11::str(instanttensor::backend_to_string(backend))]
                      = static_cast<int>(backend);
              }
              return values;
          },
          "Return backend names and their native integer values");

    m.def("file_in_memory", &instanttensor::file_in_memory,
          "Check if the file is in memory",
          pybind11::arg("filenames"));

    m.def("cleanup", &instanttensor::cleanup,
          "Clean up global cuda-related objects before python exit and cudaDeviceReset() is called");

    m.def("backend_available", &instanttensor::backend_available,
          "Check if the backend is available",
          pybind11::arg("backend"));

    m.def("backend_status", [](int backend) {
              auto status = instanttensor::backend_status(backend);
              return pybind11::make_tuple(
                  status.available, status.reason, status.warning);
          },
          "Return backend availability, rejection reason, and warning",
          pybind11::arg("backend"));
}
