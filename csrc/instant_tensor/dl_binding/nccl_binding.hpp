#pragma once

#include <instant_tensor/common.hpp>

#include <instant_tensor/dl_binding/dl_binding_utils.hpp>
#include <instant_tensor/dl_binding/cuda_binding.hpp>
#include <cstddef>

namespace instanttensor {
namespace nccl_binding {

inline bool is_rocm = false;

// Minimal types matching nccl.h ABI
typedef void* ncclComm_t;
typedef cuda_binding::cudaStream_t cudaStream_t;

enum ncclResult_t {
    ncclSuccess = 0,
};

enum ncclDataType_t {
    ncclInt8 = 0,
};

inline void* lib_handle = nullptr;

inline ncclResult_t (*ncclAllGather_fn)(const void* sendbuff, void* recvbuff, size_t sendcount,
    ncclDataType_t datatype, ncclComm_t comm, cudaStream_t stream) = nullptr;
inline ncclResult_t (*ncclCommUserRank_fn)(const ncclComm_t comm, int* rank) = nullptr;
inline ncclResult_t (*ncclCommCount_fn)(const ncclComm_t comm, int* count) = nullptr;
inline ncclResult_t (*ncclSend_fn)(const void*, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t) = nullptr;
inline ncclResult_t (*ncclRecv_fn)(void*, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t) = nullptr;
inline const char* (*ncclGetErrorString_fn)(ncclResult_t result) = nullptr;

template <typename T>
inline T resolve_nccl(const std::string& name) {
    // Preserve NCCL wrappers that may own the communicator supplied by PyTorch.
    T symbol = dl_binding_utils::resolve_global<T>(name);
    return symbol ? symbol : dl_binding_utils::resolve_required<T>(lib_handle, name);
}

inline bool init() {
    if (lib_handle != nullptr) {
        if (lib_handle == (void*)0x1) return false;
        return true;
    }

    // Try NCCL first (NVIDIA)
    lib_handle = dl_binding_utils::find_loaded_so("nccl");

    // If NCCL not found, try RCCL (AMD's NCCL for ROCm)
    if (lib_handle == nullptr) {
        lib_handle = dl_binding_utils::find_loaded_so("rccl");
        if (lib_handle != nullptr) {
            is_rocm = true;
        }
    }

    if (lib_handle == nullptr) {
        lib_handle = (void*)0x1;
        return false;
    }

    // RCCL provides NCCL-compatible API (same function names and signatures), thus we don't need things like "rcclAllGather"
    ncclAllGather_fn = resolve_nccl<decltype(ncclAllGather_fn)>("ncclAllGather");
    ncclCommUserRank_fn = resolve_nccl<decltype(ncclCommUserRank_fn)>("ncclCommUserRank");
    ncclCommCount_fn = resolve_nccl<decltype(ncclCommCount_fn)>("ncclCommCount");
    ncclSend_fn = resolve_nccl<decltype(ncclSend_fn)>("ncclSend");
    ncclRecv_fn = resolve_nccl<decltype(ncclRecv_fn)>("ncclRecv");
    ncclGetErrorString_fn = resolve_nccl<decltype(ncclGetErrorString_fn)>("ncclGetErrorString");

    return true;
}

inline ncclResult_t ncclAllGather(const void* sendbuff, void* recvbuff, size_t sendcount,
    ncclDataType_t datatype, ncclComm_t comm, cudaStream_t stream) {
    return ncclAllGather_fn(sendbuff, recvbuff, sendcount, datatype, comm, stream);
}
inline ncclResult_t ncclCommUserRank(const ncclComm_t comm, int* rank) {
    return ncclCommUserRank_fn(comm, rank);
}
inline ncclResult_t ncclCommCount(const ncclComm_t comm, int* count) {
    return ncclCommCount_fn(comm, count);
}
inline ncclResult_t ncclSend(const void* sendbuff, size_t count, ncclDataType_t datatype,
    int peer, ncclComm_t comm, cudaStream_t stream) {
    return ncclSend_fn(sendbuff, count, datatype, peer, comm, stream);
}
inline ncclResult_t ncclRecv(void* recvbuff, size_t count, ncclDataType_t datatype,
    int peer, ncclComm_t comm, cudaStream_t stream) {
    return ncclRecv_fn(recvbuff, count, datatype, peer, comm, stream);
}
inline const char* ncclGetErrorString(ncclResult_t result) {
    return ncclGetErrorString_fn(result);
}

} // namespace nccl_binding
} // namespace instanttensor

#define NCCL_CHECK(_call) \
    do { \
        ::instanttensor::nccl_binding::ncclResult_t _e = (_call); \
        if (_e != ::instanttensor::nccl_binding::ncclSuccess) { \
            ::instanttensor::print_and_throw(std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) + " '" + #_call + "' -> " + std::to_string(_e) + ":" + ::instanttensor::nccl_binding::ncclGetErrorString(_e))); \
        } \
    } while (0)
