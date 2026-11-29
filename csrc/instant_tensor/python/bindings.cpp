#include <instant_tensor/loader.hpp>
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

    namespace py = pybind11;
    using std::vector;
    using std::string;
    using instanttensor::Loader;
    py::class_<Loader>(m, "Loader")
        .def(py::init<const vector<string>&, int, int, int, size_t, size_t, size_t,
                     size_t, size_t, size_t, size_t, int,
                     const vector<std::array<size_t, 3>>&, const vector<vector<int>>&>(),
             py::call_guard<py::gil_scoped_release>())
        .def("next", [](Loader &loader) {
            instanttensor::TensorReady result;
            { py::gil_scoped_release release; result = loader.next(); }
            return py::make_tuple(result.id,
                instanttensor::pack_dlpack(reinterpret_cast<uint64_t>(result.pointer),
                    {static_cast<int64_t>(result.size)}, "int8", loader.device()));
        })
        .def("release", &Loader::release)
        .def("close", &Loader::close, py::call_guard<py::gil_scoped_release>())
        .def("check_error", &Loader::check_error)
        .def("fail", &Loader::fail)
        .def_property_readonly("storage_reads", &Loader::storage_reads)
        .def("receive_control", &Loader::receive_control)
        .def("take_control", [](Loader &loader) -> py::object {
            std::optional<instanttensor::RoutedMessage> message;
            { py::gil_scoped_release release; message = loader.take_control(); }
            if (!message) return py::none();
            return py::make_tuple(message->rank, message->message);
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
