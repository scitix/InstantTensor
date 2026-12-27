#pragma once

#include <instant_tensor/dl_binding/dl_binding_utils.hpp>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>

// Runtime dynamic loader for Apache Hadoop libhdfs.so (and libjvm.so when needed).
//
// Design and search heuristics adapted from Apache Arrow / PyArrow's HDFS shim:
//   - https://github.com/apache/arrow/blob/main/cpp/src/arrow/filesystem/hdfs_internal.cc
//     (get_potential_libjvm_paths, get_potential_libhdfs_paths, ConnectLibHdfs)
//   - https://github.com/apache/arrow/blob/main/cpp/src/arrow/filesystem/hdfs.cc
//
// Unlike Arrow's unconditional libjvm requirement, libjvm preloading here triggers only
// when dlopen(libhdfs.so) fails on a missing libjvm/JNI dependency. This allows JNI-based
// Apache Hadoop libhdfs.so to work out of the box without $JAVA_HOME/lib/server on
// LD_LIBRARY_PATH, while keeping Hadoop-ABI-compatible native shims (e.g., libhdfspp or
// test mocks without a libjvm dependency) runnable without a JDK. Note that libhdfs3 is
// explicitly rejected because its C ABI (e.g., reversed hdfsPread parameters) is
// incompatible with Apache Hadoop's <hdfs/hdfs.h>.

namespace instanttensor {
namespace hdfs_binding {

// Minimal types matching Apache Hadoop <hdfs/hdfs.h> C ABI.
struct hdfs_internal;
using hdfsFS = hdfs_internal*;

struct hdfsFile_internal;
using hdfsFile = hdfsFile_internal*;

struct hdfsBuilder;

using tSize = int32_t;
using tTime = time_t;
using tOffset = int64_t;

enum tObjectKind {
    kObjectKindFile = 'F',
    kObjectKindDirectory = 'D',
};

struct hdfsFileInfo {
    tObjectKind mKind;
    char *mName;
    tTime mLastMod;
    tOffset mSize;
    short mReplication;
    tOffset mBlockSize;
    char *mOwner;
    char *mGroup;
    short mPermissions;
    tTime mLastAccess;
};

inline std::mutex init_mutex;
inline void *lib_handle = nullptr;
inline std::string last_init_error =
    "libhdfs.so is not available on this system (set INSTANTTENSOR_LIBHDFS_PATH "
    "or HADOOP_HOME, or add libhdfs.so to LD_LIBRARY_PATH).";

inline hdfsBuilder* (*hdfsNewBuilder_fn)(void) = nullptr;
inline void (*hdfsBuilderSetForceNewInstance_fn)(hdfsBuilder*) = nullptr;
inline void (*hdfsBuilderSetNameNode_fn)(hdfsBuilder*, const char*) = nullptr;
inline void (*hdfsBuilderSetUserName_fn)(hdfsBuilder*, const char*) = nullptr;
inline hdfsFS (*hdfsBuilderConnect_fn)(hdfsBuilder*) = nullptr;
inline int (*hdfsDisconnect_fn)(hdfsFS) = nullptr;
inline hdfsFileInfo* (*hdfsGetPathInfo_fn)(hdfsFS, const char*) = nullptr;
inline void (*hdfsFreeFileInfo_fn)(hdfsFileInfo*, int) = nullptr;
inline hdfsFile (*hdfsOpenFile_fn)(hdfsFS, const char*, int, int, short, tSize) = nullptr;
inline int (*hdfsCloseFile_fn)(hdfsFS, hdfsFile) = nullptr;
inline tSize (*hdfsPread_fn)(hdfsFS, hdfsFile, tOffset, void*, tSize) = nullptr;
inline char* (*hdfsGetLastExceptionRootCause_fn)(void) = nullptr;

inline void reset_symbols() {
    hdfsNewBuilder_fn = nullptr;
    hdfsBuilderSetForceNewInstance_fn = nullptr;
    hdfsBuilderSetNameNode_fn = nullptr;
    hdfsBuilderSetUserName_fn = nullptr;
    hdfsBuilderConnect_fn = nullptr;
    hdfsDisconnect_fn = nullptr;
    hdfsGetPathInfo_fn = nullptr;
    hdfsFreeFileInfo_fn = nullptr;
    hdfsOpenFile_fn = nullptr;
    hdfsCloseFile_fn = nullptr;
    hdfsPread_fn = nullptr;
    hdfsGetLastExceptionRootCause_fn = nullptr;
}

inline bool is_ready() {
    return hdfsNewBuilder_fn != nullptr &&
           hdfsBuilderSetNameNode_fn != nullptr &&
           hdfsBuilderConnect_fn != nullptr &&
           hdfsDisconnect_fn != nullptr &&
           hdfsGetPathInfo_fn != nullptr &&
           hdfsFreeFileInfo_fn != nullptr &&
           hdfsOpenFile_fn != nullptr &&
           hdfsCloseFile_fn != nullptr &&
           hdfsPread_fn != nullptr;
}

inline void* jvm_handle = nullptr;

inline void* try_dlopen_path(const std::string &path, std::string *error_out = nullptr) {
    dlerror();
    // Use RTLD_NOW | RTLD_LOCAL so missing JNI/JVM symbols fail immediately during dlopen
    // (triggering preload_libjvm() rather than crashing lazily at connect time), while
    // keeping candidate libraries isolated and unloadable until ABI validation succeeds.
    void *handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle && error_out) {
        const char *err = dlerror();
        *error_out = err ? err : "dlopen returned null";
    }
    return handle;
}

// Preload libjvm.so with RTLD_GLOBAL so JNI-based libhdfs.so (which often lacks an
// RPATH to the JDK) can resolve its DT_NEEDED dependency on libjvm.so without
// requiring the user to pre-configure LD_LIBRARY_PATH before Python starts.
// Search paths follow Apache Arrow's get_potential_libjvm_paths() in
// cpp/src/arrow/filesystem/hdfs_internal.cc, extended for modern OpenJDK layouts.
inline bool preload_libjvm() {
    if (jvm_handle != nullptr) {
        return true;
    }
    // Promote an already-loaded libjvm.so to RTLD_GLOBAL in case another extension opened it locally.
    jvm_handle = dl_binding_utils::find_loaded_so("jvm", RTLD_GLOBAL);
    if (jvm_handle != nullptr) {
        return true;
    }

#if defined(__aarch64__)
    const std::string prefix_arch = "arm64";
    const std::string suffix_arch = "aarch64";
#else
    const std::string prefix_arch = "amd64";
    const std::string suffix_arch = "amd64";
#endif

    std::vector<std::string> prefixes;
    if (const char *java_home = std::getenv("JAVA_HOME"); java_home && *java_home) {
        prefixes.emplace_back(java_home);
    }
    const std::vector<std::string> distro_prefixes = {
        "/usr/lib/jvm/default-java",
        "/usr/lib/jvm/java",
        "/usr/lib/jvm/jre",
        "/etc/alternatives/jre",
        "/etc/alternatives/java_sdk",
        "/usr/lib/jvm/java-21-openjdk-" + prefix_arch,
        "/usr/lib/jvm/java-17-openjdk-" + prefix_arch,
        "/usr/lib/jvm/java-11-openjdk-" + prefix_arch,
        "/usr/lib/jvm/java-8-openjdk-" + prefix_arch,
        "/usr/lib/jvm",
        "/usr/lib64/jvm",
        "/usr/local/lib/jvm/default-java",
        "/usr/local/lib/jvm/java",
        "/usr/local/lib/jvm/java-8-openjdk-" + prefix_arch,
        "/usr/lib/jvm/default",
        "/usr/java/latest",
    };
    prefixes.insert(prefixes.end(), distro_prefixes.begin(), distro_prefixes.end());

    const std::vector<std::string> suffixes = {
        "/lib/server/libjvm.so",
        "/jre/lib/" + suffix_arch + "/server/libjvm.so",
        "/lib/" + suffix_arch + "/server/libjvm.so",
        "/libjvm.so",
    };

    for (const auto &prefix : prefixes) {
        for (const auto &suffix : suffixes) {
            dlerror();
            void *handle = dlopen((prefix + suffix).c_str(),
                                  RTLD_NOW | RTLD_GLOBAL | RTLD_NODELETE);
            if (handle != nullptr) {
                jvm_handle = handle;
                return true;
            }
        }
    }
    dlerror();
    jvm_handle = dlopen("libjvm.so", RTLD_NOW | RTLD_GLOBAL | RTLD_NODELETE);
    return jvm_handle != nullptr;
}

inline bool needs_libjvm_preload(const std::string &dlopen_error) {
    return dlopen_error.find("libjvm") != std::string::npos ||
           dlopen_error.find("JNI_") != std::string::npos;
}

inline void* try_dlopen_libhdfs_with_jvm_fallback(const std::string &path,
                                                  std::string *error_out = nullptr) {
    std::string err;
    void *handle = try_dlopen_path(path, &err);
    if (!handle && needs_libjvm_preload(err) && preload_libjvm()) {
        handle = try_dlopen_path(path, &err);
    }
    if (!handle && error_out) {
        *error_out = std::move(err);
    }
    return handle;
}

inline bool init() {
    std::lock_guard<std::mutex> lock(init_mutex);
    if (is_ready()) {
        return true;
    }

    void *handle = nullptr;
    const char *explicit_path = std::getenv("INSTANTTENSOR_LIBHDFS_PATH");
    if (explicit_path && *explicit_path) {
        std::string path_str(explicit_path);
        std::error_code ec;
        std::string target = std::filesystem::is_directory(path_str, ec)
            ? (std::filesystem::path(path_str) / "libhdfs.so").string()
            : path_str;
        std::string err;
        handle = try_dlopen_libhdfs_with_jvm_fallback(target, &err);
        if (!handle) {
            last_init_error = "Failed to load libhdfs from INSTANTTENSOR_LIBHDFS_PATH='" +
                              path_str + "': " + err;
            return false;
        }
    }

    if (!handle) {
        handle = dl_binding_utils::find_loaded_so("hdfs");
    }

    if (!handle) {
        // Search order follows Apache Arrow's get_potential_libhdfs_paths() in
        // cpp/src/arrow/filesystem/hdfs_internal.cc, plus HADOOP_HDFS_HOME/HADOOP_PREFIX.
        std::vector<std::string> candidate_paths;
        if (const char *arrow_dir = std::getenv("ARROW_LIBHDFS_DIR"); arrow_dir && *arrow_dir) {
            candidate_paths.push_back((std::filesystem::path(arrow_dir) / "libhdfs.so").string());
        }
        for (const char *env_name : {"HADOOP_HDFS_HOME", "HADOOP_HOME", "HADOOP_PREFIX"}) {
            if (const char *home = std::getenv(env_name); home && *home) {
                std::filesystem::path home_path(home);
                candidate_paths.push_back((home_path / "lib" / "native" / "libhdfs.so").string());
                candidate_paths.push_back((home_path / "lib" / "libhdfs.so").string());
            }
        }
        candidate_paths.push_back("libhdfs.so");
        candidate_paths.push_back("libhdfs.so.0.0.0");

        for (const auto &candidate : candidate_paths) {
            handle = try_dlopen_libhdfs_with_jvm_fallback(candidate);
            if (handle) break;
        }
    }

    if (!handle) {
        last_init_error =
            "libhdfs.so is not available on this system (set INSTANTTENSOR_LIBHDFS_PATH "
            "or HADOOP_HOME, or add libhdfs.so to LD_LIBRARY_PATH).";
        return false;
    }

    // Reject libhdfs3 up front: it exports hdfsGetLastError and uses an incompatible
    // C ABI (reversed hdfsPread parameter order and non-consuming hdfsBuilderConnect).
    if (dl_binding_utils::resolve<void*>(handle, "hdfsGetLastError") != nullptr) {
        dlclose(handle);
        last_init_error =
            "Loaded library appears to be libhdfs3 (found symbol hdfsGetLastError), which has "
            "an incompatible C ABI with Apache Hadoop libhdfs.so.";
        return false;
    }

    try {
        using dl_binding_utils::resolve;
        using dl_binding_utils::resolve_required;
        hdfsNewBuilder_fn = resolve_required<decltype(hdfsNewBuilder_fn)>(handle, "hdfsNewBuilder");
        hdfsBuilderSetForceNewInstance_fn = resolve<decltype(hdfsBuilderSetForceNewInstance_fn)>(handle, "hdfsBuilderSetForceNewInstance");
        hdfsBuilderSetNameNode_fn = resolve_required<decltype(hdfsBuilderSetNameNode_fn)>(handle, "hdfsBuilderSetNameNode");
        hdfsBuilderSetUserName_fn = resolve<decltype(hdfsBuilderSetUserName_fn)>(handle, "hdfsBuilderSetUserName");
        hdfsBuilderConnect_fn = resolve_required<decltype(hdfsBuilderConnect_fn)>(handle, "hdfsBuilderConnect");
        hdfsDisconnect_fn = resolve_required<decltype(hdfsDisconnect_fn)>(handle, "hdfsDisconnect");
        hdfsGetPathInfo_fn = resolve_required<decltype(hdfsGetPathInfo_fn)>(handle, "hdfsGetPathInfo");
        hdfsFreeFileInfo_fn = resolve_required<decltype(hdfsFreeFileInfo_fn)>(handle, "hdfsFreeFileInfo");
        hdfsOpenFile_fn = resolve_required<decltype(hdfsOpenFile_fn)>(handle, "hdfsOpenFile");
        hdfsCloseFile_fn = resolve_required<decltype(hdfsCloseFile_fn)>(handle, "hdfsCloseFile");
        hdfsPread_fn = resolve_required<decltype(hdfsPread_fn)>(handle, "hdfsPread");
        hdfsGetLastExceptionRootCause_fn = resolve<decltype(hdfsGetLastExceptionRootCause_fn)>(handle, "hdfsGetLastExceptionRootCause");
    } catch (const std::exception &e) {
        reset_symbols();
        dlclose(handle);
        last_init_error = std::string("libhdfs symbol resolution failed: ") + e.what();
        return false;
    }

    lib_handle = handle;
    return true;
}

inline std::string unavailable_reason() {
    std::lock_guard<std::mutex> lock(init_mutex);
    return last_init_error;
}

inline hdfsBuilder* hdfsNewBuilder() {
    return hdfsNewBuilder_fn();
}
inline void hdfsBuilderSetForceNewInstance(hdfsBuilder *bld) {
    if (hdfsBuilderSetForceNewInstance_fn) hdfsBuilderSetForceNewInstance_fn(bld);
}
inline void hdfsBuilderSetNameNode(hdfsBuilder *bld, const char *nn) {
    hdfsBuilderSetNameNode_fn(bld, nn);
}
inline void hdfsBuilderSetUserName(hdfsBuilder *bld, const char *user) {
    if (hdfsBuilderSetUserName_fn) hdfsBuilderSetUserName_fn(bld, user);
}
inline hdfsFS hdfsBuilderConnect(hdfsBuilder *bld) {
    return hdfsBuilderConnect_fn(bld);
}
inline int hdfsDisconnect(hdfsFS fs) {
    return hdfsDisconnect_fn(fs);
}
inline hdfsFileInfo* hdfsGetPathInfo(hdfsFS fs, const char *path) {
    return hdfsGetPathInfo_fn(fs, path);
}
inline void hdfsFreeFileInfo(hdfsFileInfo *info, int num_entries) {
    hdfsFreeFileInfo_fn(info, num_entries);
}
inline hdfsFile hdfsOpenFile(hdfsFS fs, const char *path, int flags,
                             int buffer_size, short replication, tSize block_size) {
    return hdfsOpenFile_fn(fs, path, flags, buffer_size, replication, block_size);
}
inline int hdfsCloseFile(hdfsFS fs, hdfsFile file) {
    return hdfsCloseFile_fn(fs, file);
}
inline tSize hdfsPread(hdfsFS fs, hdfsFile file, tOffset position, void *buffer, tSize length) {
    return hdfsPread_fn(fs, file, position, buffer, length);
}
// Thread-local string owned by libhdfs until the next libhdfs call on this thread; do not free.
inline const char* hdfsGetLastExceptionRootCause() {
    return hdfsGetLastExceptionRootCause_fn ? hdfsGetLastExceptionRootCause_fn() : nullptr;
}

} // namespace hdfs_binding
} // namespace instanttensor
