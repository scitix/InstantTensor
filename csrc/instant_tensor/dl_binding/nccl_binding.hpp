#pragma once

#include <instant_tensor/common.hpp>

#include <instant_tensor/dl_binding/dl_binding_utils.hpp>
#include <instant_tensor/dl_binding/cuda_binding.hpp>
#include <cstddef>
#include <mutex>

namespace instanttensor {
namespace nccl_binding {

inline bool is_rocm = false;

// Minimal types matching nccl.h ABI
typedef void* ncclComm_t;
struct ncclConfig_t;
typedef cuda_binding::cudaStream_t cudaStream_t;

enum ncclResult_t {
    ncclSuccess = 0,
};

enum ncclDataType_t {
    ncclInt8 = 0,
};

// Optional host RMA API. Keep two-sided loading usable with older NCCL and RCCL.
using ncclWindow_t = void*;
inline constexpr int NCCL_WIN_COLL_SYMMETRIC = 0x01;
struct ncclWaitSignalDesc_t { int opCnt, peer, sigIdx, ctx; };
// Match NCCL 2.29.7's NCCL_COMM_PROPERTIES_INITIALIZER and layout. Newer
// runtimes use this ABI version to decide which fields they may write.
struct ncclCommProperties_t {
    static constexpr int abi_version = 22907;
    size_t size = sizeof(ncclCommProperties_t);
    unsigned int magic = 0xcafebeef;
    unsigned int version = abi_version;
    int rank, nRanks, cudaDev, nvmlDev;
    bool deviceApiSupport, multimemSupport;
    int ginType, nLsaTeams;
    bool hostRmaSupport;
    int railedGinType;
};
static_assert(sizeof(ncclCommProperties_t) == 56 && offsetof(ncclCommProperties_t, hostRmaSupport) == 44);

inline ncclResult_t (*ncclGetVersion_fn)(int*) = nullptr;
inline ncclResult_t (*ncclCommQueryProperties_fn)(ncclComm_t, ncclCommProperties_t*) = nullptr;
inline ncclResult_t (*ncclMemAlloc_fn)(void**, size_t) = nullptr;
inline ncclResult_t (*ncclMemFree_fn)(void*) = nullptr;
inline ncclResult_t (*ncclCommWindowRegister_fn)(ncclComm_t, void*, size_t, ncclWindow_t*, int) = nullptr;
inline ncclResult_t (*ncclCommWindowDeregister_fn)(ncclComm_t, ncclWindow_t) = nullptr;
inline ncclResult_t (*ncclPutSignal_fn)(const void*, size_t, ncclDataType_t, int, ncclWindow_t, size_t,
                                        int, int, unsigned, ncclComm_t, cudaStream_t) = nullptr;
inline ncclResult_t (*ncclSignal_fn)(int, int, int, unsigned, ncclComm_t, cudaStream_t) = nullptr;
inline ncclResult_t (*ncclWaitSignal_fn)(int, ncclWaitSignalDesc_t*, ncclComm_t, cudaStream_t) = nullptr;

inline void* lib_handle = nullptr;

inline ncclResult_t (*ncclAllGather_fn)(const void* sendbuff, void* recvbuff, size_t sendcount,
    ncclDataType_t datatype, ncclComm_t comm, cudaStream_t stream) = nullptr;
inline ncclResult_t (*ncclCommUserRank_fn)(const ncclComm_t comm, int* rank) = nullptr;
inline ncclResult_t (*ncclCommCount_fn)(const ncclComm_t comm, int* count) = nullptr;
inline ncclResult_t (*ncclCommSplit_fn)(ncclComm_t, int, int, ncclComm_t*, ncclConfig_t*) = nullptr;
inline ncclResult_t (*ncclCommDestroy_fn)(ncclComm_t) = nullptr;
inline ncclResult_t (*ncclCommAbort_fn)(ncclComm_t) = nullptr;
inline ncclResult_t (*ncclSend_fn)(const void*, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t) = nullptr;
inline ncclResult_t (*ncclRecv_fn)(void*, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t) = nullptr;
inline const char* (*ncclGetErrorString_fn)(ncclResult_t result) = nullptr;

template <typename T>
inline T resolve_nccl(const std::string& name, bool required = true) {
    // Preserve NCCL wrappers that may own the communicator supplied by PyTorch.
    if (T symbol = dl_binding_utils::resolve_global<T>(name)) return symbol;
    return required ? dl_binding_utils::resolve_required<T>(lib_handle, name)
                    : dl_binding_utils::resolve<T>(lib_handle, name);
}

inline void resolve_symbols() {
    // RCCL provides NCCL-compatible API (same function names and signatures), thus we don't need things like "rcclAllGather"
    ncclAllGather_fn = resolve_nccl<decltype(ncclAllGather_fn)>("ncclAllGather");
    ncclCommUserRank_fn = resolve_nccl<decltype(ncclCommUserRank_fn)>("ncclCommUserRank");
    ncclCommCount_fn = resolve_nccl<decltype(ncclCommCount_fn)>("ncclCommCount");
    ncclCommSplit_fn = resolve_nccl<decltype(ncclCommSplit_fn)>("ncclCommSplit", false);
    ncclCommDestroy_fn = resolve_nccl<decltype(ncclCommDestroy_fn)>("ncclCommDestroy", false);
    ncclCommAbort_fn = resolve_nccl<decltype(ncclCommAbort_fn)>("ncclCommAbort", false);
    ncclSend_fn = resolve_nccl<decltype(ncclSend_fn)>("ncclSend");
    ncclRecv_fn = resolve_nccl<decltype(ncclRecv_fn)>("ncclRecv");
    ncclGetErrorString_fn = resolve_nccl<decltype(ncclGetErrorString_fn)>("ncclGetErrorString");

    ncclGetVersion_fn = resolve_nccl<decltype(ncclGetVersion_fn)>("ncclGetVersion", false);
    ncclCommQueryProperties_fn = resolve_nccl<decltype(ncclCommQueryProperties_fn)>("ncclCommQueryProperties", false);
    ncclMemAlloc_fn = resolve_nccl<decltype(ncclMemAlloc_fn)>("ncclMemAlloc", false);
    ncclMemFree_fn = resolve_nccl<decltype(ncclMemFree_fn)>("ncclMemFree", false);
    ncclCommWindowRegister_fn = resolve_nccl<decltype(ncclCommWindowRegister_fn)>("ncclCommWindowRegister", false);
    ncclCommWindowDeregister_fn = resolve_nccl<decltype(ncclCommWindowDeregister_fn)>("ncclCommWindowDeregister", false);
    ncclPutSignal_fn = resolve_nccl<decltype(ncclPutSignal_fn)>("ncclPutSignal", false);
    ncclSignal_fn = resolve_nccl<decltype(ncclSignal_fn)>("ncclSignal", false);
    ncclWaitSignal_fn = resolve_nccl<decltype(ncclWaitSignal_fn)>("ncclWaitSignal", false);
}

inline bool init() {
    static std::mutex init_mutex;
    std::lock_guard lock(init_mutex);
    if (lib_handle != nullptr) return lib_handle != (void*)0x1;

    lib_handle = dl_binding_utils::find_loaded_so("nccl");
    if (!lib_handle) {
        lib_handle = dl_binding_utils::find_loaded_so("rccl");
        is_rocm = lib_handle != nullptr;
    }
    if (!lib_handle) {
        lib_handle = (void*)0x1;
        return false;
    }

    try {
        resolve_symbols();
    } catch (...) {
        dlclose(lib_handle);
        lib_handle = nullptr;
        is_rocm = false;
        throw;
    }
    return true;
}

inline bool has_comm_split_api() {
    return ncclCommSplit_fn && ncclCommDestroy_fn && ncclCommAbort_fn;
}

inline bool has_host_rma_api() {
    return ncclGetVersion_fn && ncclCommQueryProperties_fn && ncclMemAlloc_fn && ncclMemFree_fn &&
           ncclCommWindowRegister_fn && ncclCommWindowDeregister_fn &&
           ncclPutSignal_fn && ncclSignal_fn && ncclWaitSignal_fn;
}
inline ncclResult_t ncclGetVersion(int *version) { return ncclGetVersion_fn(version); }
inline ncclResult_t ncclCommQueryProperties(ncclComm_t comm, ncclCommProperties_t *props) {
    return ncclCommQueryProperties_fn(comm, props);
}
inline ncclResult_t ncclMemAlloc(void **ptr, size_t size) { return ncclMemAlloc_fn(ptr, size); }
inline ncclResult_t ncclMemFree(void *ptr) { return ncclMemFree_fn(ptr); }
inline ncclResult_t ncclCommWindowRegister(ncclComm_t comm, void *ptr, size_t size, ncclWindow_t *window, int flags) {
    return ncclCommWindowRegister_fn(comm, ptr, size, window, flags);
}
inline ncclResult_t ncclCommWindowDeregister(ncclComm_t comm, ncclWindow_t window) {
    return ncclCommWindowDeregister_fn(comm, window);
}
inline ncclResult_t ncclSignal(int peer, ncclComm_t comm, cudaStream_t stream) {
    return ncclSignal_fn(peer, 0, 0, 0, comm, stream);
}
inline ncclResult_t ncclPutSignal(const void *source, size_t size, int peer, ncclWindow_t window,
                                 size_t offset, ncclComm_t comm, cudaStream_t stream) {
    // Use one signal and context per peer. Empty tensors still consume a signal.
    if (!size) return ncclSignal(peer, comm, stream);
    return ncclPutSignal_fn(source, size, ncclInt8, peer, window, offset, 0, 0, 0, comm, stream);
}
inline ncclResult_t ncclWaitSignal(int peer, ncclComm_t comm, cudaStream_t stream) {
    ncclWaitSignalDesc_t signal{1, peer, 0, 0};
    return ncclWaitSignal_fn(1, &signal, comm, stream);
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
inline ncclResult_t ncclCommSplit(ncclComm_t parent, int color, int key, ncclComm_t *child, ncclConfig_t *config) {
    return ncclCommSplit_fn(parent, color, key, child, config);
}
inline ncclResult_t ncclCommDestroy(ncclComm_t comm) { return ncclCommDestroy_fn(comm); }
inline ncclResult_t ncclCommAbort(ncclComm_t comm) { return ncclCommAbort_fn(comm); }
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
