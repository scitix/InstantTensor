#include <instant_tensor/loader.hpp>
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
    py::class_<Loader>(m, "Loader")
        .def(py::init([](const vector<string>& filenames, int device, int rank, int world_size,
                        size_t communicator, size_t staging_size, size_t device_buffer_size,
                        size_t aligned_maximum_tensor_size, size_t chunk_size, size_t io_depth,
                        int backend,
                        const vector<std::tuple<size_t, size_t, size_t>>& tensor_ranges,
                        vector<vector<int>> tensor_target_ranks, bool trace_enabled, int transfer_backend) {
            if (tensor_ranges.size() != tensor_target_ranks.size())
                throw std::invalid_argument("tensor ranges and target ranks must have the same length");
            vector<instanttensor::TensorInfo> tensors;
            tensors.reserve(tensor_ranges.size());
            for (size_t tensor_id = 0; tensor_id < tensor_ranges.size(); ++tensor_id) {
                const auto &[file_index, file_offset, tensor_size] = tensor_ranges[tensor_id];
                tensors.push_back({file_index, file_offset, tensor_size,
                                   std::move(tensor_target_ranks[tensor_id])});
            }
            return std::make_unique<Loader>(filenames, device, rank, world_size, communicator,
                staging_size, device_buffer_size, aligned_maximum_tensor_size,
                chunk_size, io_depth, backend, std::move(tensors), trace_enabled,
                static_cast<instanttensor::TransferBackend>(transfer_backend));
        }), py::call_guard<py::gil_scoped_release>())
        .def("next", [](Loader &loader) {
            instanttensor::UserReadyTensor result;
            { py::gil_scoped_release release; result = loader.next(); }
            return py::make_tuple(result.tensor_id,
                instanttensor::pack_dlpack(reinterpret_cast<uint64_t>(result.data),
                    {static_cast<int64_t>(result.size)}, "int8", loader.device()));
        })
        .def("register_transfer_window", &Loader::register_transfer_window, py::call_guard<py::gil_scoped_release>())
        .def("cancel_open", &Loader::cancel_open, py::call_guard<py::gil_scoped_release>())
        .def("release", &Loader::release)
        .def("close", &Loader::close, py::call_guard<py::gil_scoped_release>())
        .def("take_trace", [](Loader &loader) {
            auto recorder = loader.take_trace();
            py::dict result;
            auto export_log = [&](const char *name, const instanttensor::tracing::Log &log) {
                py::list records;
                for (const auto &event : log.events)
                    records.append(py::make_tuple(event.kind, event.tensor_id, event.start,
                                                  event.end, event.arg0, event.arg1, event.arg2));
                result[name] = std::move(records);
            };
            export_log("io", recorder->io);
            export_log("device", recorder->device);
            export_log("coordinator", recorder->coordinator);
            auto export_gpu = [&](const char *name, const std::deque<instanttensor::tracing::GPUOperation> &log) {
                py::list records;
                for (const auto &op : log)
                    records.append(py::make_tuple(op.tensor_id, op.submitted, op.enqueued, op.start,
                                                  op.stop, op.observed, op.arg0, op.arg1));
                result[name] = std::move(records);
            };
            export_gpu("copy", recorder->copy);
            export_gpu("transfer", recorder->transfer);
            return result;
        })
        .def("check_error", &Loader::check_error)
        .def("fail", &Loader::fail)
        .def_property_readonly("storage_reads", &Loader::storage_reads)
        .def("receive_control", [](Loader &loader, const std::array<int64_t, 9>& record) {
            const auto &[kind, tensor_id, source_rank, destination_rank, origin_rank,
                         buffer_phase, source_msn, destination_msn, global_msn] = record;
            instanttensor::ControlMessage control{kind, tensor_id, source_rank, destination_rank, origin_rank,
                                                  buffer_phase, source_msn, destination_msn, global_msn};
            if (control.uses_peer_fields()) {
                control.peer_sequence = record[6];
                control.destination_offset = record[7];
            }
            loader.receive_control(control);
        })
        .def("take_control", [](Loader &loader) -> py::object {
            std::optional<instanttensor::RoutedControlMessage> message;
            { py::gil_scoped_release release; message = loader.take_control(); }
            if (!message) return py::none();
            const auto &control = message->message;
            return py::make_tuple(message->peer_rank, std::array<int64_t, 9>{
                control.kind, control.tensor_id, control.source_rank, control.destination_rank,
                control.origin_rank, control.buffer_phase,
                control.uses_peer_fields() ? control.peer_sequence : control.source_msn,
                control.uses_peer_fields() ? control.destination_offset : control.destination_msn, control.global_msn});
        });

    m.def("transfer_backend_values", []() {
        using instanttensor::TransferBackend;
        py::dict values;
        values["NCCL_TWO_SIDED"] = static_cast<int>(TransferBackend::NCCL_TWO_SIDED);
        values["NCCL_ONE_SIDED"] = static_cast<int>(TransferBackend::NCCL_ONE_SIDED);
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
