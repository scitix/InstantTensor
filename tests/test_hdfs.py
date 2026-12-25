"""Unit and pipeline tests for Backend.HDFS using a dynamically loaded mock libhdfs.so."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from instanttensor import Backend, safe_open
import instanttensor._internal.loader as impl


MOCK_LIBHDFS_C_SOURCE = r"""
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

extern "C" {

struct hdfs_internal {
    std::string namenode;
    std::string user;
    std::string root;
};
using hdfsFS = hdfs_internal*;

struct hdfsFile_internal {
    int fd;
};
using hdfsFile = hdfsFile_internal*;

struct hdfsBuilder {
    std::string namenode;
    std::string user;
    uint16_t port = 0;
    bool force_new_instance = false;
};

using tSize = int32_t;
using tTime = time_t;
using tOffset = int64_t;
using tPort = uint16_t;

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

static std::mutex log_mutex;
static bool eintr_injected = false;
static thread_local std::string last_exception_root_cause;

char* hdfsGetLastExceptionRootCause(void) {
    return last_exception_root_cause.empty()
        ? nullptr
        : const_cast<char*>(last_exception_root_cause.c_str());
}

static std::string resolve_local_path(hdfsFS fs, const char *path) {
    std::string rel = path ? path : "";
    if (!rel.empty() && rel.front() != '/') {
        rel = "/" + rel;
    }
    return fs->root + rel;
}

static void record_event(const std::string &line) {
    const char *log_path = std::getenv("MOCK_HDFS_LOG");
    if (!log_path || !*log_path) return;
    std::lock_guard<std::mutex> lock(log_mutex);
    std::ofstream out(log_path, std::ios::app);
    out << line << "\n";
}

hdfsBuilder* hdfsNewBuilder(void) {
    return new hdfsBuilder{};
}

void hdfsBuilderSetForceNewInstance(hdfsBuilder *bld) {
    if (bld) bld->force_new_instance = true;
}

void hdfsBuilderSetNameNode(hdfsBuilder *bld, const char *nn) {
    if (bld && nn) bld->namenode = nn;
}

void hdfsBuilderSetNameNodePort(hdfsBuilder *bld, tPort port) {
    if (bld) bld->port = port;
}

void hdfsBuilderSetUserName(hdfsBuilder *bld, const char *user) {
    if (bld && user) bld->user = user;
}

void hdfsFreeBuilder(hdfsBuilder *bld) {
    delete bld;
}

hdfsFS hdfsBuilderConnect(hdfsBuilder *bld) {
    if (!bld) {
        errno = EINVAL;
        return nullptr;
    }
    const char *root = std::getenv("MOCK_HDFS_ROOT");
    std::string nn = bld->namenode;
    std::string user = bld->user;
    bool force_new = bld->force_new_instance;
    delete bld;
    if (!root || !*root) {
        errno = ENOENT;
        return nullptr;
    }
    record_event("CONNECT|" + nn + "|" + user + "|" + (force_new ? "FORCE_NEW" : "SHARED"));
    return new hdfs_internal{nn, user, root};
}

int hdfsDisconnect(hdfsFS fs) {
    if (!fs) return 0;
    record_event("DISCONNECT|" + fs->namenode);
    delete fs;
    return 0;
}

hdfsFileInfo* hdfsGetPathInfo(hdfsFS fs, const char *path) {
    if (!fs || !path) {
        errno = EINVAL;
        return nullptr;
    }
    std::string full = resolve_local_path(fs, path);
    struct stat st{};
    if (::stat(full.c_str(), &st) != 0) {
        last_exception_root_cause = std::string("java.io.FileNotFoundException: ") + path;
        return nullptr;
    }
    last_exception_root_cause.clear();
    auto *info = new hdfsFileInfo{};
    info->mKind = S_ISDIR(st.st_mode) ? kObjectKindDirectory : kObjectKindFile;
    info->mName = strdup(path);
    info->mLastMod = st.st_mtime;
    info->mSize = static_cast<tOffset>(st.st_size);
    info->mReplication = 3;
    info->mBlockSize = 128LL << 20;
    info->mOwner = strdup("hdfs");
    info->mGroup = strdup("supergroup");
    info->mPermissions = 0644;
    info->mLastAccess = st.st_atime;
    return info;
}

void hdfsFreeFileInfo(hdfsFileInfo *info, int numEntries) {
    if (!info) return;
    for (int i = 0; i < numEntries; ++i) {
        free(info[i].mName);
        free(info[i].mOwner);
        free(info[i].mGroup);
    }
    delete[] (numEntries > 1 ? info : nullptr);
    if (numEntries == 1) delete info;
}

hdfsFile hdfsOpenFile(hdfsFS fs, const char *path, int flags, int, short, tSize) {
    if (!fs || !path) {
        errno = EINVAL;
        return nullptr;
    }
    std::string full = resolve_local_path(fs, path);
    int fd = ::open(full.c_str(), flags);
    if (fd < 0) {
        return nullptr;
    }
    return new hdfsFile_internal{fd};
}

int hdfsCloseFile(hdfsFS, hdfsFile file) {
    if (!file) return 0;
    int rc = ::close(file->fd);
    delete file;
    return rc;
}

tSize hdfsPread(hdfsFS, hdfsFile file, tOffset position, void *buffer, tSize length) {
    if (!file || length < 0) {
        errno = EINVAL;
        return -1;
    }
    const char *inject_eintr = std::getenv("MOCK_HDFS_INJECT_EINTR_ONCE");
    if (inject_eintr && std::strcmp(inject_eintr, "1") == 0) {
        std::lock_guard<std::mutex> lock(log_mutex);
        if (!eintr_injected) {
            eintr_injected = true;
            errno = EINTR;
            return -1;
        }
    }
    tSize capped = length;
    if (const char *max_pread = std::getenv("MOCK_HDFS_MAX_PREAD"); max_pread && *max_pread) {
        long limit = std::strtol(max_pread, nullptr, 10);
        if (limit > 0 && capped > static_cast<tSize>(limit)) {
            capped = static_cast<tSize>(limit);
        }
    }
    ssize_t n = ::pread(file->fd, buffer, static_cast<size_t>(capped), static_cast<off_t>(position));
    if (n < 0) return -1;
    return static_cast<tSize>(n);
}

} // extern "C"
"""


def write_raw_safetensors(path: Path, metadata: dict, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    path.write_bytes(len(header).to_bytes(8, "little") + header + payload)


@pytest.fixture(scope="module")
def mock_libhdfs_so(tmp_path_factory) -> Path:
    if not shutil.which("g++"):
        pytest.skip("g++ is required to build mock libhdfs.so")
    build_dir = tmp_path_factory.mktemp("mock_libhdfs")
    src = build_dir / "mock_hdfs.cpp"
    so_path = build_dir / "libhdfs.so"
    src.write_text(MOCK_LIBHDFS_C_SOURCE, encoding="utf-8")
    proc = subprocess.run(
        ["g++", "-std=c++20", "-O2", "-shared", "-fPIC", str(src), "-o", str(so_path)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return so_path


def test_hdfs_backend_status_when_missing_or_invalid_in_clean_process(tmp_path, mock_libhdfs_so):
    root = Path(__file__).resolve().parents[1]
    base_env = {
        k: v for k, v in os.environ.items()
        if k not in (
            "INSTANTTENSOR_LIBHDFS_PATH",
            "HADOOP_HOME",
            "HADOOP_HDFS_HOME",
            "HADOOP_PREFIX",
            "ARROW_LIBHDFS_DIR",
            "LD_LIBRARY_PATH",
        )
    }
    base_env["PYTHONPATH"] = str(root)

    code = (
        "import ctypes, pathlib; "
        "from instanttensor import Backend; "
        "from instanttensor._internal.loader import _C; "
        "sys_has_hdfs = True\n"
        "try:\n"
        "    ctypes.CDLL('libhdfs.so')\n"
        "except OSError:\n"
        "    sys_has_hdfs = False\n"
        "avail, reason, warn = _C.backend_status(Backend.HDFS.value); "
        "maps = pathlib.Path('/proc/self/maps').read_text(); "
        "print(sys_has_hdfs, '|', avail, '|', 'mock_jvm_probe' in maps, '|', reason)"
    )

    # Also stage a mock libjvm.so under JAVA_HOME to verify preload_libjvm() does NOT
    # pollute the process when libhdfs.so itself is absent on disk.
    probe_jdk_dir = tmp_path / "mock_jvm_probe" / "lib" / "server"
    probe_jdk_dir.mkdir(parents=True)
    probe_jvm_src = tmp_path / "probe_jvm.cpp"
    probe_jvm_so = probe_jdk_dir / "libjvm.so"
    probe_jvm_src.write_text('extern "C" int probe_jvm_sym() { return 1; }\n', encoding="utf-8")
    build_probe_jvm = subprocess.run(
        ["g++", "-std=c++20", "-O2", "-shared", "-fPIC", str(probe_jvm_src), "-o", str(probe_jvm_so)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert build_probe_jvm.returncode == 0, build_probe_jvm.stdout + build_probe_jvm.stderr

    missing_run = subprocess.run(
        [sys.executable, "-c", code],
        env=dict(base_env, JAVA_HOME=str(tmp_path / "mock_jvm_probe")),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert missing_run.returncode == 0, missing_run.stdout + missing_run.stderr
    if missing_run.stdout.startswith("False |"):
        assert missing_run.stdout.startswith("False | False | False |")
        assert "libhdfs" in missing_run.stdout

    simple_code = (
        "from instanttensor import Backend; "
        "from instanttensor._internal.loader import _C; "
        "avail, reason, warn = _C.backend_status(Backend.HDFS.value); "
        "print(avail, '|', reason)"
    )

    bad_env = dict(base_env, INSTANTTENSOR_LIBHDFS_PATH="/nonexistent/path/to/libhdfs.so")
    bad_run = subprocess.run(
        [sys.executable, "-c", simple_code],
        env=bad_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert bad_run.returncode == 0, bad_run.stdout + bad_run.stderr
    assert bad_run.stdout.startswith("False |")
    assert "INSTANTTENSOR_LIBHDFS_PATH" in bad_run.stdout

    # Directory path WITH trailing slash loads <dir>/libhdfs.so cleanly.
    dir_with_slash_env = dict(
        base_env,
        INSTANTTENSOR_LIBHDFS_PATH=str(mock_libhdfs_so.parent) + "/",
    )
    dir_ok_run = subprocess.run(
        [sys.executable, "-c", simple_code],
        env=dir_with_slash_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert dir_ok_run.returncode == 0, dir_ok_run.stdout + dir_ok_run.stderr
    assert dir_ok_run.stdout.startswith("True |")

    # Existing empty directory reports missing libhdfs.so, NOT "Is a directory".
    empty_dir = tmp_path / "empty_native_dir"
    empty_dir.mkdir()
    empty_dir_run = subprocess.run(
        [sys.executable, "-c", simple_code],
        env=dict(base_env, INSTANTTENSOR_LIBHDFS_PATH=str(empty_dir)),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert empty_dir_run.returncode == 0, empty_dir_run.stdout + empty_dir_run.stderr
    assert empty_dir_run.stdout.startswith("False |")
    assert "Is a directory" not in empty_dir_run.stdout
    assert "libhdfs.so" in empty_dir_run.stdout

    # Rejects incompatible libhdfs3 C ABI (detected via hdfsGetLastError) and unloads it.
    libhdfs3_src = tmp_path / "mock_libhdfs3.cpp"
    libhdfs3_so = tmp_path / "libhdfs3.so"
    libhdfs3_src.write_text(
        MOCK_LIBHDFS_C_SOURCE + '\nextern "C" const char* hdfsGetLastError() { return ""; }\n',
        encoding="utf-8",
    )
    build_h3 = subprocess.run(
        ["g++", "-std=c++20", "-O2", "-shared", "-fPIC", str(libhdfs3_src), "-o", str(libhdfs3_so)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert build_h3.returncode == 0, build_h3.stdout + build_h3.stderr
    h3_code = (
        "import pathlib; "
        "from instanttensor import Backend; "
        "from instanttensor._internal.loader import _C; "
        "avail, reason, _ = _C.backend_status(Backend.HDFS.value); "
        "maps = pathlib.Path('/proc/self/maps').read_text(); "
        "print(avail, '|', 'libhdfs3.so' in maps, '|', reason)"
    )
    h3_run = subprocess.run(
        [sys.executable, "-c", h3_code],
        env=dict(base_env, INSTANTTENSOR_LIBHDFS_PATH=str(libhdfs3_so)),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert h3_run.returncode == 0, h3_run.stdout + h3_run.stderr
    assert h3_run.stdout.startswith("False | False |")
    assert "libhdfs3" in h3_run.stdout


def test_jni_libhdfs_preloads_libjvm_from_java_home_without_ld_library_path(tmp_path):
    """Simulate JNI libhdfs.so with DT_NEEDED=libjvm.so and no RPATH or LD_LIBRARY_PATH."""
    if not shutil.which("g++"):
        pytest.skip("g++ is required")
    root = Path(__file__).resolve().parents[1]

    jdk_server_dir = tmp_path / "jdk" / "lib" / "server"
    jdk_server_dir.mkdir(parents=True)
    jvm_src = tmp_path / "mock_jvm.cpp"
    jvm_so = jdk_server_dir / "libjvm.so"
    jvm_src.write_text('extern "C" int JNI_CreateJavaVM() { return 42; }\n', encoding="utf-8")
    build_jvm = subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-shared",
            "-fPIC",
            "-Wl,-soname,libjvm.so",
            str(jvm_src),
            "-o",
            str(jvm_so),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert build_jvm.returncode == 0, build_jvm.stdout + build_jvm.stderr

    hadoop_native_dir = tmp_path / "hadoop_hdfs" / "lib" / "native"
    hadoop_native_dir.mkdir(parents=True)
    jni_hdfs_src = tmp_path / "mock_jni_hdfs.cpp"
    jni_hdfs_so = hadoop_native_dir / "libhdfs.so"
    jni_hdfs_src.write_text(
        MOCK_LIBHDFS_C_SOURCE
        + '\nextern "C" int JNI_CreateJavaVM();\n'
        + "__attribute__((used)) static int force_jvm_dep() { return JNI_CreateJavaVM(); }\n",
        encoding="utf-8",
    )
    # 1. Link against libjvm.so WITHOUT -Wl,-rpath (DT_NEEDED=libjvm.so).
    build_hdfs = subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-shared",
            "-fPIC",
            "-Wl,--no-as-needed",
            str(jni_hdfs_src),
            f"-L{jdk_server_dir}",
            "-ljvm",
            "-o",
            str(jni_hdfs_so),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert build_hdfs.returncode == 0, build_hdfs.stdout + build_hdfs.stderr

    # 2. Also build a variant WITHOUT -ljvm (unresolved PLT reference to JNI_CreateJavaVM)
    #    to verify RTLD_NOW triggers preload_libjvm() eagerly on "JNI_" symbol errors.
    no_dt_hdfs_so = tmp_path / "libhdfs_no_dt_needed.so"
    build_no_dt = subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-shared",
            "-fPIC",
            str(jni_hdfs_src),
            "-o",
            str(no_dt_hdfs_so),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert build_no_dt.returncode == 0, build_no_dt.stdout + build_no_dt.stderr

    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "INSTANTTENSOR_LIBHDFS_PATH",
            "HADOOP_HOME",
            "HADOOP_HDFS_HOME",
            "HADOOP_PREFIX",
            "ARROW_LIBHDFS_DIR",
            "LD_LIBRARY_PATH",
        )
    }
    env["PYTHONPATH"] = str(root)
    env["JAVA_HOME"] = str(tmp_path / "jdk")
    env["HADOOP_HDFS_HOME"] = str(tmp_path / "hadoop_hdfs")

    code = (
        "from instanttensor import Backend; "
        "from instanttensor._internal.loader import _C; "
        "avail, reason, _ = _C.backend_status(Backend.HDFS.value); "
        "assert avail, reason; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip() == "OK"

    no_dt_env = dict(env, INSTANTTENSOR_LIBHDFS_PATH=str(no_dt_hdfs_so))
    no_dt_env.pop("HADOOP_HDFS_HOME", None)
    proc_no_dt = subprocess.run(
        [sys.executable, "-c", code],
        env=no_dt_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_no_dt.returncode == 0, proc_no_dt.stdout + proc_no_dt.stderr
    assert proc_no_dt.stdout.strip() == "OK"


@pytest.fixture()
def hdfs_test_env(tmp_path, mock_libhdfs_so, monkeypatch):
    hdfs_root = tmp_path / "hdfs_root"
    hdfs_root.mkdir()
    log_file = tmp_path / "hdfs_events.log"
    monkeypatch.setenv("INSTANTTENSOR_LIBHDFS_PATH", str(mock_libhdfs_so))
    monkeypatch.setenv("MOCK_HDFS_ROOT", str(hdfs_root))
    monkeypatch.setenv("MOCK_HDFS_LOG", str(log_file))
    monkeypatch.setenv("MOCK_HDFS_MAX_PREAD", "1024")
    monkeypatch.setenv("MOCK_HDFS_INJECT_EINTR_ONCE", "1")
    impl._C.cleanup_hdfs()
    yield hdfs_root, log_file
    impl._C.cleanup_hdfs()


def test_hdfs_metadata_uri_variants_and_large_header(hdfs_test_env):
    hdfs_root, log_file = hdfs_test_env
    available, reason, _ = impl._C.backend_status(Backend.HDFS.value)
    assert available, reason

    small_file = hdfs_root / "models" / "small.safetensors"
    write_raw_safetensors(
        small_file,
        {
            "__metadata__": {"format": "pt"},
            "w": {"dtype": "I8", "shape": [5], "data_offsets": [0, 5]},
        },
        payload=b"hello",
    )

    # PathLike local path continues to work via read_safetensors_metadata(Path(...)).
    local_meta, local_tensors, _ = impl.read_safetensors_metadata(small_file)
    assert local_meta == {"format": "pt"}
    assert local_tensors["w"]["data_offsets"] == [0, 5]

    for uri, expected_nn, expected_user in [
        ("hdfs://nn-primary:8020/models/small.safetensors", "hdfs://nn-primary:8020", ""),
        ("hdfs://alice@ha-nameservice/models/small.safetensors", "hdfs://ha-nameservice", "alice"),
        ("hdfs:///models/small.safetensors", "default", ""),
        ("viewfs://federation-ns/models/small.safetensors", "viewfs://federation-ns", ""),
        ("viewfs:///models/small.safetensors", "viewfs:///", ""),
    ]:
        impl._C.cleanup_hdfs()
        log_file.write_text("", encoding="utf-8")
        file_meta, tensor_meta, header_size = impl.read_safetensors_metadata(uri)
        assert file_meta == {"format": "pt"}
        assert tensor_meta["w"]["data_offsets"] == [0, 5]
        assert header_size + 5 == small_file.stat().st_size
        events = log_file.read_text(encoding="utf-8").splitlines()
        assert f"CONNECT|{expected_nn}|{expected_user}|FORCE_NEW" in events

    # Exercise header > 64 KiB (requires two-step header pread in C++).
    large_meta = {}
    offset = 0
    for idx in range(1500):
        large_meta[f"model.layers.{idx}.self_attn.q_proj.weight"] = {
            "dtype": "I8",
            "shape": [4],
            "data_offsets": [offset, offset + 4],
        }
        offset += 4
    large_file = hdfs_root / "models" / "large_header.safetensors"
    write_raw_safetensors(large_file, large_meta, payload=b"x" * offset)

    _, parsed_large, large_header_size = impl.read_safetensors_metadata(
        "hdfs://nn-primary:8020/models/large_header.safetensors"
    )
    assert large_header_size > 64 * 1024
    assert len(parsed_large) == 1500


def test_hdfs_metadata_error_handling(hdfs_test_env):
    hdfs_root, _ = hdfs_test_env

    with pytest.raises(RuntimeError, match=r"Failed to stat HDFS file.*FileNotFoundException"):
        impl.read_safetensors_metadata("hdfs://nn:8020/models/missing.safetensors")

    (hdfs_root / "dir_only").mkdir()
    with pytest.raises(RuntimeError, match="directory"):
        impl.read_safetensors_metadata("hdfs://nn:8020/dir_only")

    short_file = hdfs_root / "short.safetensors"
    short_file.write_bytes(b"1234567")
    with pytest.raises(ValueError, match="8-byte metadata length field"):
        impl.read_safetensors_metadata("hdfs://nn:8020/short.safetensors")

    # Guard against corrupt uint64_max metadata length without huge allocation.
    corrupt_len = hdfs_root / "corrupt_len.safetensors"
    corrupt_len.write_bytes(b"\xff" * 8 + b"payload_bytes")
    with pytest.raises(ValueError, match="metadata header size"):
        impl.read_safetensors_metadata("hdfs://nn:8020/corrupt_len.safetensors")

    # Guard against oversized (>100 MiB) metadata headers even when file_size >= header_size.
    oversized_hdr = hdfs_root / "oversized_hdr.safetensors"
    bad_meta_len = impl.MAX_SAFETENSORS_HEADER_SIZE + 16
    with oversized_hdr.open("wb") as f:
        f.write(bad_meta_len.to_bytes(8, "little"))
        f.truncate(8 + bad_meta_len + 64)
    with pytest.raises(ValueError, match="exceeds maximum allowed"):
        impl.read_safetensors_metadata("hdfs://nn:8020/oversized_hdr.safetensors")
    with pytest.raises(ValueError, match="exceeds maximum allowed"):
        impl.read_safetensors_metadata(oversized_hdr)

    short_payload = hdfs_root / "short_payload.safetensors"
    write_raw_safetensors(
        short_payload,
        {"w": {"dtype": "I8", "shape": [8], "data_offsets": [0, 8]}},
        payload=b"123",
    )
    with pytest.raises(ValueError, match="last tensor payload end"):
        impl.read_safetensors_metadata("hdfs://nn:8020/short_payload.safetensors")


def test_hadoop_classpath_auto_bootstrap(tmp_path, monkeypatch):
    bin_dir = tmp_path / "hadoop_home" / "bin"
    bin_dir.mkdir(parents=True)
    hadoop_script = bin_dir / "hadoop"
    expanded_jars = (
        "/opt/hadoop/share/hadoop/common/hadoop-common-3.3.6.jar:"
        "/opt/hadoop/share/hadoop/hdfs/hadoop-hdfs-client-3.3.6.jar"
    )
    hadoop_script.write_text(
        "#!/bin/sh\n"
        "if [ \"$1\" = \"classpath\" ] && [ \"$2\" = \"--glob\" ]; then\n"
        f"  echo '{expanded_jars}'\n"
        "fi\n",
        encoding="utf-8",
    )
    hadoop_script.chmod(0o755)

    # 1. If HADOOP_HOME is not yet set, _ensure_hadoop_classpath does not latch failure.
    monkeypatch.delenv("CLASSPATH", raising=False)
    monkeypatch.delenv("HADOOP_HOME", raising=False)
    monkeypatch.delenv("HADOOP_PREFIX", raising=False)
    monkeypatch.delenv("HADOOP_HDFS_HOME", raising=False)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(impl, "_hadoop_classpath_initialized", False)
    impl._ensure_hadoop_classpath()
    assert impl._hadoop_classpath_initialized is False

    # 2. Unexpanded wildcard CLASSPATH (from `hadoop classpath` without --glob) and
    #    unrelated third-party .jar entries still trigger `hadoop classpath --glob`.
    monkeypatch.setenv(
        "CLASSPATH",
        "/opt/agent/profiler.jar:/opt/hadoop/share/hadoop/common/*",
    )
    monkeypatch.setenv("HADOOP_HOME", str(tmp_path / "hadoop_home"))
    monkeypatch.setenv("HADOOP_CONF_DIR", "/etc/hadoop/conf")

    impl._ensure_hadoop_classpath()
    classpath = os.environ.get("CLASSPATH", "")
    entries = classpath.split(os.pathsep)
    assert entries[0] == "/etc/hadoop/conf"
    assert "/opt/hadoop/share/hadoop/common/hadoop-common-3.3.6.jar" in entries
    assert "/opt/hadoop/share/hadoop/hdfs/hadoop-hdfs-client-3.3.6.jar" in entries
    assert "/opt/agent/profiler.jar" in entries
    assert impl._hadoop_classpath_initialized is True

    # 3. When hadoop-common-*.jar or shaded hadoop-client-api-*.jar is already expanded
    #    on CLASSPATH, skip invoking `hadoop` while still ensuring HADOOP_CONF_DIR is present.
    for preconfigured in (
        expanded_jars,
        "/opt/spark/jars/hadoop-client-api-3.3.6.jar:/opt/spark/jars/hadoop-client-runtime-3.3.6.jar",
    ):
        monkeypatch.setattr(impl, "_hadoop_classpath_initialized", False)
        monkeypatch.setenv("HADOOP_HOME", "/nonexistent/hadoop")
        monkeypatch.setenv("HADOOP_CONF_DIR", "/custom/hadoop/conf")
        monkeypatch.setenv("CLASSPATH", preconfigured)
        impl._ensure_hadoop_classpath()
        assert os.environ["CLASSPATH"].split(os.pathsep)[0] == "/custom/hadoop/conf"
        assert impl._hadoop_classpath_initialized is True

    # 3b. When `hadoop` CLI is absent and CLASSPATH has custom fat JARs, HADOOP_CONF_DIR is still prepended.
    monkeypatch.setattr(impl, "_hadoop_classpath_initialized", False)
    monkeypatch.setenv("HADOOP_HOME", "/nonexistent/hadoop")
    monkeypatch.setenv("HADOOP_CONF_DIR", "/etc/hadoop/conf")
    monkeypatch.setenv("CLASSPATH", "/opt/app/custom-shaded.jar")
    impl._ensure_hadoop_classpath()
    assert os.environ["CLASSPATH"].split(os.pathsep) == [
        "/etc/hadoop/conf",
        "/opt/app/custom-shaded.jar",
    ]

    # 4. Concurrent callers block until `hadoop classpath --glob` completes rather than
    #    racing ahead with an empty CLASSPATH.
    calls_log = tmp_path / "hadoop_calls.log"
    hadoop_script.write_text(
        "#!/bin/sh\n"
        "if [ \"$1\" = \"classpath\" ] && [ \"$2\" = \"--glob\" ]; then\n"
        f"  echo call >> '{calls_log}'\n"
        "  sleep 0.1\n"
        f"  echo '{expanded_jars}'\n"
        "fi\n",
        encoding="utf-8",
    )
    hadoop_script.chmod(0o755)
    monkeypatch.setattr(impl, "_hadoop_classpath_initialized", False)
    monkeypatch.delenv("CLASSPATH", raising=False)
    monkeypatch.setenv("HADOOP_HOME", str(tmp_path / "hadoop_home"))
    monkeypatch.delenv("HADOOP_CONF_DIR", raising=False)

    barrier = threading.Barrier(8)

    def worker():
        barrier.wait()
        impl._ensure_hadoop_classpath()
        return os.environ.get("CLASSPATH", "")

    with ThreadPoolExecutor(max_workers=8) as pool:
        observed = list(pool.map(lambda _: worker(), range(8)))

    assert all("hadoop-common-3.3.6.jar" in cp for cp in observed)
    assert len(calls_log.read_text(encoding="utf-8").splitlines()) == 1


def test_safe_open_prepare_routing_and_validation(hdfs_test_env):
    hdfs_root, _ = hdfs_test_env
    shard0 = hdfs_root / "ckpt" / "model-00001-of-00002.safetensors"
    shard1 = hdfs_root / "ckpt" / "model-00002-of-00002.safetensors"
    for idx, shard in enumerate((shard0, shard1)):
        write_raw_safetensors(
            shard,
            {f"layer.{idx}.weight": {"dtype": "F32", "shape": [16], "data_offsets": [0, 64]}},
            payload=b"\x00" * 64,
        )

    def open_prepare_only(filenames, **kwargs):
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(torch.cuda, "device"))
            stack.enter_context(
                mock.patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=SimpleNamespace(
                        is_integrated=False, managed_memory=True, unified_addressing=True
                    ),
                )
            )
            stack.enter_context(
                mock.patch.object(torch.cuda, "mem_get_info", return_value=(1 << 30, 1 << 30))
            )
            return safe_open(filenames, "pt", "cuda:0", load_now=False, **kwargs)

    # 1. Auto-selects Backend.HDFS for hdfs:// URIs.
    loader = open_prepare_only(
        [
            "hdfs://nn:8020/ckpt/model-00001-of-00002.safetensors",
            "hdfs://nn:8020/ckpt/model-00002-of-00002.safetensors",
        ]
    )
    assert loader.backend == Backend.HDFS
    assert loader.chunk_size == 8 * 1024 * 1024
    assert loader.keys() == ["layer.0.weight", "layer.1.weight"]

    # 2. Explicit Backend.HDFS supports plain HDFS paths on the default NameNode,
    #    and never probes host tmpfs via file_in_memory() even if paths collide locally.
    with mock.patch.object(
        impl,
        "file_in_memory",
        side_effect=AssertionError("file_in_memory must not run on HDFS paths"),
    ):
        plain_loader = open_prepare_only(
            [
                "/ckpt/model-00001-of-00002.safetensors",
                "/ckpt/model-00002-of-00002.safetensors",
            ],
            backend=Backend.HDFS,
        )
    assert plain_loader.backend == Backend.HDFS
    assert plain_loader.keys() == ["layer.0.weight", "layer.1.weight"]

    # 3. Rejects mixing HDFS URIs with local file paths.
    with pytest.raises(ValueError, match="cannot mix HDFS URIs and local paths"):
        open_prepare_only(
            ["hdfs://nn:8020/ckpt/model-00001-of-00002.safetensors", str(shard1)]
        )

    # 4. Rejects incompatible local backends for HDFS URIs.
    with pytest.raises(ValueError, match="HDFS URIs require Backend.HDFS"):
        open_prepare_only(
            ["hdfs://nn:8020/ckpt/model-00001-of-00002.safetensors"],
            backend=Backend.MMAP,
        )

    # 5. Mixed candidate lists (e.g. INSTANTTENSOR_BACKEND=HDFS,MMAP) select Backend.HDFS
    #    for hdfs:// URIs, while stripping Backend.HDFS for local file paths.
    mixed_candidates = [Backend.HDFS, Backend.MMAP]
    hdfs_from_mixed = open_prepare_only(
        ["hdfs://nn:8020/ckpt/model-00001-of-00002.safetensors"],
        backend=mixed_candidates,
    )
    assert hdfs_from_mixed.backend == Backend.HDFS

    with mock.patch.object(
        impl,
        "_ensure_hadoop_classpath",
        side_effect=AssertionError("local paths must not trigger Hadoop CLASSPATH init"),
    ):
        local_from_mixed = open_prepare_only(
            [str(shard0), str(shard1)],
            backend=mixed_candidates,
        )
    assert local_from_mixed.backend == Backend.MMAP
    assert local_from_mixed.keys() == ["layer.0.weight", "layer.1.weight"]


def test_cpp_loader_end_to_end_pipeline_via_dlopen_libhdfs(tmp_path, mock_libhdfs_so):
    root = Path(__file__).resolve().parents[1]
    hdfs_root = tmp_path / "e2e_hdfs"
    hdfs_root.mkdir()

    def pattern_payload(tensor_id: int, length: int) -> bytes:
        return bytes(((tensor_id * 37 + j * 13 + 7) & 0xFF) for j in range(length))

    # Shard 0: unaligned sizes (6 B, 4095 B, 4097 B, 12345 B).
    f0_sizes = [6, 4095, 4097, 12345]
    f0_meta = {}
    f0_payload = bytearray()
    off = 0
    for idx, sz in enumerate(f0_sizes):
        f0_meta[f"u{idx}"] = {"dtype": "U8", "shape": [sz], "data_offsets": [off, off + sz]}
        f0_payload.extend(pattern_payload(idx, sz))
        off += sz
    write_raw_safetensors(hdfs_root / "models" / "shard0.safetensors", f0_meta, bytes(f0_payload))

    # Shard 1: 8 x 32 KiB tensors forcing staging & device ring-buffer reuse.
    f1_meta = {}
    f1_payload = bytearray()
    off = 0
    for idx in range(8):
        tensor_id = len(f0_sizes) + idx
        sz = 32768
        f1_meta[f"w{idx}"] = {"dtype": "U8", "shape": [sz], "data_offsets": [off, off + sz]}
        f1_payload.extend(pattern_payload(tensor_id, sz))
        off += sz
    write_raw_safetensors(hdfs_root / "models" / "shard1.safetensors", f1_meta, bytes(f1_payload))

    harness_bin = tmp_path / "hdfs_e2e_harness"
    includes = [
        root / "csrc",
        root / "csrc/third_party/atomic_queue/include",
    ]
    compile_proc = subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-pthread",
            "-ffunction-sections",
            "-fdata-sections",
            "-Wl,--gc-sections",
            *(f"-I{inc}" for inc in includes),
            str(root / "tests/cpp/test_hdfs_pipeline.cpp"),
            "-ldl",
            "-o",
            str(harness_bin),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert compile_proc.returncode == 0, compile_proc.stdout + compile_proc.stderr

    env = dict(
        os.environ,
        INSTANTTENSOR_LIBHDFS_PATH=str(mock_libhdfs_so),
        MOCK_HDFS_ROOT=str(hdfs_root),
        MOCK_HDFS_MAX_PREAD="3000",  # Force multi-pread stitching across chunks.
        MOCK_HDFS_INJECT_EINTR_ONCE="1",
    )
    run_proc = subprocess.run(
        [
            str(harness_bin),
            "hdfs://cluster-nn:8020/models/shard0.safetensors",
            "hdfs://cluster-nn:8020/models/shard1.safetensors",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert run_proc.returncode == 0, run_proc.stdout + run_proc.stderr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_gpu_safe_open_from_hdfs_uri(hdfs_test_env):
    from safetensors.torch import save_file

    hdfs_root, _ = hdfs_test_env
    expected = {
        "a": torch.arange(1025, dtype=torch.float32),
        "b": torch.arange(17, dtype=torch.int8),
    }
    save_file(expected, str(hdfs_root / "gpu_model.safetensors"))

    loaded = {}
    with safe_open(
        "hdfs://gpu-nn:8020/gpu_model.safetensors",
        framework="pt",
        device=0,
        chunk_size=64 * 1024,
        io_depth=4,
    ) as f:
        for name, tensor in f.tensors():
            loaded[name] = tensor.cpu()

    assert set(loaded) == set(expected)
    for name, exp in expected.items():
        torch.testing.assert_close(loaded[name], exp)
