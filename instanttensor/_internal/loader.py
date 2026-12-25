import os
import shutil
import subprocess
import sys
import threading
import time
import json
import re
import fnmatch
import warnings
import torch # must before instanttensor._C
import torch.distributed as dist
import instanttensor._C as _C
from .resources import negotiate_resources
from .buffers import resolve_buffer_sizes
from .transport import Transport
from functools import wraps
from enum import Enum
from typing import Union, Generator, Optional, Callable, Literal
import atexit
import array
import hashlib
import struct
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor


def env_debug():
    return os.environ.get("INSTANTTENSOR_DEBUG", "0") == "1"


def env_trace_dir():
    return os.environ.get("INSTANTTENSOR_TRACE_DIR")


def debug_log(message, *args):
    if env_debug():
        if args:
            message = message % args
        print(f"[InstantTensor][DEBUG] {message}", file=sys.stderr, flush=True)


try:
    atexit.register(_C.cleanup)
except AttributeError:
    # _C module is mocked (e.g., during Sphinx documentation build)
    debug_log("instanttensor._C is mocked, skipping cleanup registration")


# How to choose a backend:
#   Direct I/O:
#     Use Direct I/O when a model is expected to be loaded only once over a long
#     period. It avoids first-read slowdowns from page cache misses and prevents
#     page cache pollution. Prefer URING > AIO > CUFILE: URING delivers the best
#     performance on newer platforms, AIO has the broadest compatibility, and
#     CUFILE requires GDS support and should be chosen carefully because its high
#     throughput can be offset by cuFile initialization overhead.
#   Buffered I/O:
#     Use buffered I/O when the same model is expected to be loaded repeatedly
#     within a short period. It improves later reads, although the first read is
#     usually slower than Direct I/O. Prefer URING_BUFFERED > AIO_BUFFERED > MMAP:
#     URING_BUFFERED is faster but less compatible than AIO_BUFFERED, while MMAP
#     is usable in this scenario but not recommended.
#   Memory I/O:
#     When storing models on an in-memory filesystem such as tmpfs to accelerate
#     loading, prefer MMAP > URING_BUFFERED > AIO_BUFFERED. MMAP provides the
#     best performance and compatibility; the other two backends work but are not
#     recommended for this case.
# Default backend:
#   InstantTensor uses MMAP by default for in-memory filesystems. In other cases,
#   it tries URING first and falls back to AIO to balance performance and broad
#   compatibility.
_backend_values = _C.backend_values()


class Backend(Enum):
    AIO = _backend_values["AIO"]
    AIO_BUFFERED = _backend_values["AIO_BUFFERED"]
    URING = _backend_values["URING"]
    URING_BUFFERED = _backend_values["URING_BUFFERED"]
    CUFILE = _backend_values["CUFILE"]
    MMAP = _backend_values["MMAP"]
    FGDS = _backend_values["FGDS"]
    HDFS = _backend_values["HDFS"]


del _backend_values


_transfer_backend_values = _C.transfer_backend_values()


class TransferBackend(Enum):
    NCCL_TWO_SIDED = _transfer_backend_values["NCCL_TWO_SIDED"]
    NCCL_ONE_SIDED = _transfer_backend_values["NCCL_ONE_SIDED"]


del _transfer_backend_values


class BackendPolicy(Enum):
    BUFFERED = "BUFFERED"


default_backend = [Backend.URING, Backend.AIO]
default_buffered_io_backend = [Backend.URING_BUFFERED, Backend.MMAP]
default_in_memory_backend = [Backend.MMAP]
available_in_memory_backends = [Backend.MMAP, Backend.URING_BUFFERED, Backend.AIO_BUFFERED]
MAX_IO_DEPTH = _C.MAX_IO_DEPTH
MAX_CHUNK_SIZE = _C.MAX_CHUNK_SIZE


BackendCandidate = Union[Backend, BackendPolicy]
BackendCandidates = Optional[Union[BackendCandidate, list[BackendCandidate]]]
_emitted_backend_warnings = set()


@dataclass(frozen=True)
class OpenConfig:
    chunk_size: Optional[int]
    io_depth: Optional[int]
    max_free_mem_usage: Optional[float]
    backend: BackendCandidates
    staging_buffer_size: Optional[int]
    device_buffer_size: Optional[int]


def parse_backend(name: str) -> BackendCandidate:
    str_to_backend = {backend.name: backend for backend in Backend}
    str_to_backend.update({policy.name: policy for policy in BackendPolicy})
    name = name.strip()
    if name not in str_to_backend:
        raise ValueError(f"backend={name} is invalid. Available backends: {str_to_backend.keys()}")
    return str_to_backend[name]


def expand_backend_candidate(backend: BackendCandidate) -> list[Backend]:
    if isinstance(backend, Backend):
        return [backend]
    if backend == BackendPolicy.BUFFERED:
        return list(default_buffered_io_backend)
    raise TypeError("backend must be a `Backend`, `BackendPolicy`, or list of them")


def parse_backend_candidates(backends: BackendCandidates) -> Optional[list[Backend]]:
    if backends is None:
        return None

    backend_list = backends if isinstance(backends, list) else [backends]
    if len(backend_list) == 0:
        raise ValueError("backend cannot be an empty list; use None to select the default backend candidates")

    candidates = []
    for backend in backend_list:
        if not isinstance(backend, (Backend, BackendPolicy)):
            raise TypeError("backend must be a `Backend`, `BackendPolicy`, or list of them")
        candidates.extend(expand_backend_candidate(backend))
    return candidates


def backend_names(backends: list[Backend]) -> list[str]:
    return [backend.name for backend in backends]


def emit_backend_warning(message: str) -> None:
    if not message or message in _emitted_backend_warnings:
        return

    warnings.warn(
        message,
        RuntimeWarning,
        stacklevel=3,
    )
    _emitted_backend_warnings.add(message)


def negotiate_backend(
    candidates: list[Backend], device, process_group,
) -> Backend:
    statuses = {backend: _C.backend_status(backend.value) for backend in candidates}
    # Index by backend ID so different candidate lists and orders remain compatible.
    backend_count = max(backend.value for backend in Backend) + 1
    values = [0] * backend_count
    for backend, (available, _, _) in statuses.items():
        values[backend.value] = int(available)
    if process_group is not None:
        selection = torch.tensor(values, dtype=torch.uint8, device=device)
        dist.all_reduce(selection, op=dist.ReduceOp.MIN, group=process_group)
        values = selection.tolist()
    if not any(values):
        if process_group is None:
            candidates_str = ", ".join(backend_names(candidates))
            rejected_str = " ".join(reason or f"{backend.name} is not available on this system."
                                    for backend, (_, reason, _) in statuses.items())
            raise RuntimeError(
                f"No available backend was found among candidates [{candidates_str}]. "
                f"{rejected_str}"
            )
        raise RuntimeError("No backend is available on every rank in the process group")

    backend = next(backend for backend in candidates if values[backend.value])
    if process_group is not None:
        if dist.get_rank(process_group) == 0:
            selection.zero_()
            selection[backend.value] = 1
        # Other ranks retain the intersection; MIN distributes rank 0's single choice.
        dist.all_reduce(selection, op=dist.ReduceOp.MIN, group=process_group)
        backend = Backend(selection.tolist().index(1))
    emit_backend_warning(statuses[backend][2])
    debug_log("Using backend %s", backend.name)
    return backend


def env_backend():
    ret = os.environ.get("INSTANTTENSOR_BACKEND")
    if ret is None:
        return None
    candidates = [parse_backend(name) for name in ret.split(",") if name.strip()]
    if not candidates:
        raise ValueError("INSTANTTENSOR_BACKEND cannot be empty")
    return candidates

def env_chunk_size():
    ret = os.environ.get("INSTANTTENSOR_CHUNK_SIZE")
    return int(ret) if ret is not None else None

def env_io_depth():
    ret = os.environ.get("INSTANTTENSOR_IO_DEPTH")
    return int(ret) if ret is not None else None

def env_max_free_mem_usage():
    ret = os.environ.get("INSTANTTENSOR_MAX_FREE_MEM_USAGE")
    return float(ret) if ret is not None else None

def env_buffer_size():
    ret = os.environ.get("INSTANTTENSOR_BUFFER_SIZE")
    return int(ret) if ret is not None else None


def env_device_buffer_size():
    ret = os.environ.get("INSTANTTENSOR_DEVICE_BUFFER_SIZE")
    return int(ret) if ret is not None else None


def env_staging_buffer_size():
    ret = os.environ.get("INSTANTTENSOR_STAGING_BUFFER_SIZE")
    return int(ret) if ret is not None else None


def resolve_open_config(
    chunk_size: Optional[int],
    io_depth: Optional[int],
    max_free_mem_usage: Optional[float],
    backend: BackendCandidates,
    *,
    buffer_size: Optional[int],
    staging_buffer_size: Optional[int],
    device_buffer_size: Optional[int],
) -> OpenConfig:
    if buffer_size is not None and device_buffer_size is not None:
        raise ValueError("Specify device_buffer_size or buffer_size, not both")
    if device_buffer_size is None and buffer_size is None:
        device_buffer_size = env_device_buffer_size()
        if device_buffer_size is None:
            buffer_size = env_buffer_size()
    if buffer_size is not None:
        warnings.warn("buffer_size is deprecated; use device_buffer_size", DeprecationWarning, stacklevel=3)
        device_buffer_size = buffer_size
    if staging_buffer_size is None:
        staging_buffer_size = env_staging_buffer_size()
    return OpenConfig(
        chunk_size=chunk_size if chunk_size is not None else env_chunk_size(),
        io_depth=io_depth if io_depth is not None else env_io_depth(),
        max_free_mem_usage=(
            max_free_mem_usage
            if max_free_mem_usage is not None
            else env_max_free_mem_usage()
        ),
        backend=backend if backend is not None else env_backend(),
        staging_buffer_size=None if staging_buffer_size is None else int(staging_buffer_size),
        device_buffer_size=None if device_buffer_size is None else int(device_buffer_size),
    )

# runai reference: https://github.com/run-ai/runai-model-streamer/blob/0.15.6/py/runai_model_streamer/runai_model_streamer/safetensors_streamer/safetensors_pytorch.py
# safetensors reference: https://github.com/safetensors/safetensors/blob/main/bindings/python/py_src/safetensors/torch.py

def get_safetensors_dtype_map() -> dict:
    safetensors_to_torch_dtype = {
        "F64": torch.float64,
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8":  torch.int8,
        "U8":  torch.uint8,
        "BOOL": torch.bool,
        "C64": torch.complex64,
    }

    # Add unsigned types if available (PyTorch >= 2.3.0)
    for st_name, torch_name in [("U64", "uint64"), ("U32", "uint32"), ("U16", "uint16")]:
        if hasattr(torch, torch_name):
            safetensors_to_torch_dtype[st_name] = getattr(torch, torch_name)

    # Experimental types with their PyTorch attribute names
    # Note: If a type is listed here but not available in the current PyTorch version,
    # it won't be added to the type map. If a file contains such a dtype (e.g., "F4"),
    # get_torch_dtype() will raise a clear ValueError: "Unsupported dtype 'F4'".
    # This is correct forward-compatible behavior - fail fast with a clear error message.
    _EXPERIMENTAL_ALIASES = {
        "F8_E4M3": ["float8_e4m3fn"],
        "F8_E4M3FNUZ": ["float8_e4m3fnuz"],
        "F8_E5M2": ["float8_e5m2"],
        "F8_E5M2FNUZ": ["float8_e5m2fnuz"],
        "F8_E8M0": ["float8_e8m0fnu", "float8_e8m0fnuz"],
        "F4":      ["float4_e2m1fn_x2"],  # Not yet in PyTorch (as of 2.5.1)
        # FP6 is not supported by PyTorch yet
    }

    for st_type, torch_aliases in _EXPERIMENTAL_ALIASES.items():
        for alias in torch_aliases:
            if hasattr(torch, alias):
                safetensors_to_torch_dtype[st_type] = getattr(torch, alias)
                break

    return safetensors_to_torch_dtype

safetensors_to_torch_dtype = get_safetensors_dtype_map()



# PyArrow HDFS runtime CLASSPATH discovery reference:
#   - https://github.com/apache/arrow/blob/maint-14.0.0/python/pyarrow/hdfs.py
#     (_maybe_set_hadoop_classpath, _derive_hadoop_classpath, _hadoop_classpath_glob)
#   - https://github.com/apache/arrow/blob/main/python/pyarrow/_hdfs.pyx
HDFS_URI_PREFIXES = ("hdfs://", "viewfs://")
MAX_SAFETENSORS_HEADER_SIZE = 100 * 1024 * 1024
_HADOOP_CLIENT_JAR_RE = re.compile(r"hadoop-(?:common|client-api)[^/:]*\.jar")
_hadoop_classpath_lock = threading.Lock()
_hadoop_classpath_initialized = False


def is_hdfs_uri(filename: Union[str, os.PathLike]) -> bool:
    return isinstance(filename, str) and filename.startswith(HDFS_URI_PREFIXES)


def _resolve_hadoop_conf_dir() -> str:
    conf_dir = os.environ.get("HADOOP_CONF_DIR", "")
    if conf_dir:
        return conf_dir
    for env_name in ("HADOOP_HOME", "HADOOP_PREFIX", "HADOOP_HDFS_HOME"):
        home = os.environ.get(env_name)
        if home:
            default_conf = os.path.join(home, "etc", "hadoop")
            if os.path.isdir(default_conf):
                return default_conf
    return ""


def _prepend_conf_dir_if_missing(conf_dir: str, classpath: str) -> str:
    if not conf_dir:
        return classpath
    if not classpath:
        return conf_dir
    if conf_dir in classpath.split(os.pathsep):
        return classpath
    return os.pathsep.join([conf_dir, classpath])


def _ensure_hadoop_classpath() -> None:
    """Populate CLASSPATH with expanded Hadoop JARs (`hadoop classpath --glob`) for JNI libhdfs.

    Note: JNI_CreateJavaVM (-Djava.class.path=...) does NOT expand `*` wildcards, so an
    existing `CLASSPATH` containing unexpanded `/path/to/hadoop/*` entries or unrelated
    third-party `.jar` files must still be augmented via `hadoop classpath --glob`.
    Guarded by a lock so concurrent threads never race into JNI_CreateJavaVM before
    CLASSPATH discovery finishes.
    """
    global _hadoop_classpath_initialized
    if _hadoop_classpath_initialized:
        return

    with _hadoop_classpath_lock:
        if _hadoop_classpath_initialized:
            return

        existing = os.environ.get("CLASSPATH", "")
        conf_dir = _resolve_hadoop_conf_dir()
        if _HADOOP_CLIENT_JAR_RE.search(existing):
            updated = _prepend_conf_dir_if_missing(conf_dir, existing)
            if updated != existing:
                os.environ["CLASSPATH"] = updated
            _hadoop_classpath_initialized = True
            return

        hadoop_bin = shutil.which("hadoop")
        if hadoop_bin is None:
            for env_name in ("HADOOP_HOME", "HADOOP_PREFIX", "HADOOP_HDFS_HOME"):
                home = os.environ.get(env_name)
                if home:
                    candidate = os.path.join(home, "bin", "hadoop")
                    if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                        hadoop_bin = candidate
                        break
        if hadoop_bin is None:
            if existing and conf_dir:
                os.environ["CLASSPATH"] = _prepend_conf_dir_if_missing(conf_dir, existing)
            return

        try:
            proc = subprocess.run(
                [hadoop_bin, "classpath", "--glob"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            if existing and conf_dir:
                os.environ["CLASSPATH"] = _prepend_conf_dir_if_missing(conf_dir, existing)
            return

        classpath = proc.stdout.strip()
        if proc.returncode != 0 or not classpath:
            if existing and conf_dir:
                os.environ["CLASSPATH"] = _prepend_conf_dir_if_missing(conf_dir, existing)
            return

        merged = []
        seen = set()
        for group in (conf_dir, classpath, existing):
            if not group:
                continue
            for entry in group.split(os.pathsep):
                if entry and entry not in seen:
                    seen.add(entry)
                    merged.append(entry)
        os.environ["CLASSPATH"] = os.pathsep.join(merged)
        _hadoop_classpath_initialized = True


def _validate_and_parse_safetensors_header(
    filename: Union[str, os.PathLike], file_size: int, header_prefix_and_body: bytes
) -> tuple:
    if file_size < 8 or len(header_prefix_and_body) < 8:
        raise ValueError(
            f"Invalid safetensors file {filename!r}: file size {file_size} B "
            "is smaller than the 8-byte metadata length field"
        )

    metadata_size = int.from_bytes(header_prefix_and_body[:8], "little")
    header_size = 8 + metadata_size
    if file_size < header_size:
        raise ValueError(
            f"Invalid safetensors file {filename!r}: file size {file_size} B "
            f"is smaller than the metadata header size {header_size} B"
        )
    if metadata_size > MAX_SAFETENSORS_HEADER_SIZE:
        raise ValueError(
            f"Invalid safetensors file {filename!r}: metadata header size "
            f"{metadata_size} B exceeds maximum allowed {MAX_SAFETENSORS_HEADER_SIZE} B"
        )
    if len(header_prefix_and_body) < header_size:
        raise ValueError(
            f"Invalid safetensors file {filename!r}: truncated metadata header read "
            f"({len(header_prefix_and_body)} B < {header_size} B)"
        )

    metadata_str = header_prefix_and_body[8:header_size].decode("utf-8")
    tensor_metadata = json.loads(metadata_str)
    file_metadata = tensor_metadata.pop("__metadata__", None)

    if not tensor_metadata:
        return file_metadata, tensor_metadata, header_size

    last_tensor_name, last_tensor = next(reversed(tensor_metadata.items()))
    data_offsets = last_tensor.get("data_offsets")
    if (
        not isinstance(data_offsets, list)
        or len(data_offsets) != 2
        or not all(isinstance(offset, int) and offset >= 0 for offset in data_offsets)
        or data_offsets[1] < data_offsets[0]
    ):
        raise ValueError(
            f"Invalid safetensors file {filename!r}: invalid data_offsets for "
            f"tensor {last_tensor_name!r}"
        )

    payload_end = header_size + data_offsets[1]
    if file_size < payload_end:
        raise ValueError(
            f"Invalid safetensors file {filename!r}: file size {file_size} B "
            f"is smaller than the last tensor payload end {payload_end} B"
        )

    return file_metadata, tensor_metadata, header_size


def read_safetensors_metadata(filename: str, *, use_hdfs: bool = False) -> tuple:
    """Read the safetensors metadata from a local or HDFS file.
    
    This function reads the header metadata from a safetensors file, which
    contains information about the tensors stored in the file.
    
    Args:
        filename: Path or ``hdfs://`` / ``viewfs://`` URI to the safetensors file.
        use_hdfs: Force reading via ``libhdfs`` even when ``filename`` has no URI scheme.
    
    Returns:
        A tuple containing:
            - file_metadata (``dict`` or ``None``): File-level metadata if present
            - tensor_metadata (``dict``): Dictionary mapping tensor names to their
              metadata (shape, dtype, offsets, etc.)
            - header_size (``int``): Size of the metadata header in bytes (including the 8 bytes of metadata size)
    
    Raises:
        FileNotFoundError: If the specified local file does not exist.
        RuntimeError: If an HDFS operation fails.
        ValueError: If the file format is invalid.
    
    Example:
        >>> file_meta, tensor_meta, header_size = read_safetensors_metadata("model.safetensors")
        >>> print(f"Found {len(tensor_meta)} tensors")
        >>> print(f"Header size: {header_size} bytes")
    """
    if use_hdfs or is_hdfs_uri(filename):
        _ensure_hadoop_classpath()
        file_size, header_bytes = _C.hdfs_read_header_bytes(os.fspath(filename))
        return _validate_and_parse_safetensors_header(filename, file_size, header_bytes)

    with open(filename, "rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        if file_size < 8:
            return _validate_and_parse_safetensors_header(filename, file_size, b"")

        metadata_size_bytes = f.read(8)
        metadata_size = int.from_bytes(metadata_size_bytes, "little")
        header_size = 8 + metadata_size
        if file_size < header_size or metadata_size > MAX_SAFETENSORS_HEADER_SIZE:
            return _validate_and_parse_safetensors_header(filename, file_size, metadata_size_bytes)

        header_body = f.read(metadata_size)
        return _validate_and_parse_safetensors_header(
            filename, file_size, metadata_size_bytes + header_body
        )

def file_in_memory(filename: str) -> bool:
    """Check if a file is located in an in-memory filesystem.
    
    This helper function determines whether a file is stored in a tmpfs or
    ramfs filesystem, which affects the I/O strategy used by InstantTensor.
    
    Args:
        filename: Path to the file to check.
    
    Returns:
        ``True`` if the file is in an in-memory filesystem (tmpfs/ramfs),
        ``False`` otherwise.
    
    Example:
        >>> if file_in_memory("model.safetensors"):
        ...     print("File is in memory, using optimized path")
        ... else:
        ...     print("File is on disk, using standard I/O")
    """
    return _C.file_in_memory(filename)

def get_tensor_size(shape: list[int], dtype: torch.dtype) -> int:
    ret = torch.tensor([], dtype=dtype).element_size()
    for s in shape:
        ret *= s
    return ret


def compile_name_matcher(
    name_patterns: Optional[list[str]],
    tensor_name_match_mode: Literal["exact", "glob", "regex"] = "glob",
) -> Callable[[str], bool]:
    if tensor_name_match_mode not in ("exact", "glob", "regex"):
        raise ValueError("tensor_name_match_mode must be 'exact', 'glob', or 'regex'")
    if name_patterns is not None and (
        not isinstance(name_patterns, list)
        or any(not isinstance(pattern, str) for pattern in name_patterns)
    ):
        raise TypeError("Name patterns must be a list of strings")
    if name_patterns is None:
        return lambda name: True
    if tensor_name_match_mode == "exact":
        return set(name_patterns).__contains__

    exact_names = set()
    patterns = []
    for pattern in name_patterns:
        # Glob patterns without these metacharacters are literal names.
        if tensor_name_match_mode == "glob" and not any(char in pattern for char in "*?["):
            exact_names.add(pattern)
            continue
        try:
            patterns.append(re.compile(
                fnmatch.translate(pattern) if tensor_name_match_mode == "glob" else pattern
            ))
        except re.error as error:
            raise ValueError(f"Invalid regex pattern {pattern!r}: {error}") from error
    if not patterns:
        return exact_names.__contains__
    if exact_names:
        return lambda name: name in exact_names or any(
            pattern.fullmatch(name) is not None for pattern in patterns
        )
    return lambda name: any(pattern.fullmatch(name) is not None for pattern in patterns)


def on_loader_device(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with torch.cuda.device(self.device):
            return method(self, *args, **kwargs)
    return wrapped


class safe_open:
    """Load safetensors onto a GPU, optionally sharing storage reads across ranks.

    ``tensors()`` yields tensors in readiness order. ``keys()`` and
    ``offset_keys()`` enumerate all names in static file-offset order.
    Use a context manager: exiting early finishes outstanding loading and
    forwarding, and waits for the other ranks before releasing the pools.

    Args:
        filename: File path or list of paths, sorted before loading. Passing all
            shards together avoids repeatedly initializing the loader.
        framework: Currently only ``"pt"`` is supported.
        device: CUDA device accepted by ``torch.device``.
        process_group: Optional PyTorch process group. All members must enter
            with identical file metadata and configuration, except for their
            tensor selections and local GPU indices. Loading exclusively borrows
            its NCCL communicator until close; do not use this group for other
            communication during loading. A failure during initialization or
            loading can invalidate the group.
        buffer_size: Deprecated alias for ``device_buffer_size``.
        staging_buffer_size: Byte capacity of the storage IO pool. Defaults
            from tensor sizes, chunk size, IO depth and the memory budget.
            Must be page aligned. Uses pinned host memory, or device memory with CUFILE/FGDS.
        device_buffer_size: Byte capacity of the final GPU pool. Must fit two
            aligned maximum-sized tensors plus at least one shared alignment unit.
            Shared capacity defaults to up to 512 MiB within the budget.
            Must be a multiple of the tensor alignment (16 B).
            Explicit pool sizes are preserved; unusable sizes raise an error.
        chunk_size: Maximum storage read size, rounded up to a page, at most
            1 GiB. Tensors can span multiple reads; adjacent tensors are not merged.
        io_depth: Maximum number of outstanding storage reads on this rank.
            Also sets the worker count for MMAP, CUFILE, FGDS and HDFS.
            Independent of final GPU pool capacity; at most 1024.
        max_free_mem_usage: Fraction of negotiated host/device memory available
            for pools (default 0.5). CUFILE/FGDS split the device budget equally
            between staging and final storage. Integrated GPUs first split the
            scaled host budget equally between host and device.
        load_now: Start background loading immediately (default True). False
            prepares metadata/configuration and starts loading on context entry.
        copy: True (default) returns independent tensors that remain valid
            after the context exits. False returns views into the loader's
            GPU buffer. Consume each view before advancing the iterator or
            exiting the context, whichever comes first.
            Treat these views as read-only. Writing to a ``copy=False`` tensor
            can cause other ranks to receive incorrect data during forwarding.
        backend: Backend/BackendPolicy or ordered candidate list. Defaults to
            URING then AIO for disk, MMAP for tmpfs/ramfs, and HDFS for
            ``hdfs://`` or ``viewfs://`` URIs. BUFFERED expands to
            URING_BUFFERED, MMAP. Distributed selection uses rank
            zero's order among backends available on every rank.
        transfer_backend: Rank-to-rank GPU transport. By default, use
            ``TransferBackend.NCCL_ONE_SIDED`` (put/wait) if every rank has
            NCCL 2.29.7 or newer and reports host RMA support. Otherwise use
            ``TransferBackend.NCCL_TWO_SIDED`` (send/receive). Explicitly
            requesting an unavailable backend raises an error. Window registration
            runs asynchronously by default. Registration failures can
            invalidate the process group. Ignored for a single rank.
        tensor_filter: Optional name-pattern list interpreted using
            ``tensor_name_match_mode``. None selects all, [] selects none.
            Selections may differ across ranks. Each needed tensor is read once
            globally and forwarded only to the ranks that selected it.
        tensor_name_match_mode: ``"glob"`` (default), ``"exact"`` or ``"regex"``.
            Matching covers the entire name and is case-sensitive by default.

    Numeric IO settings and pool sizes accept corresponding ``INSTANTTENSOR_*``
    environment variables when omitted. Explicit arguments take precedence.

    Example:
        >>> with safe_open("model.safetensors", framework="pt", device=0) as f:
        ...     tensors = dict(f.tensors())
    """
    def __init__(self, filename: Union[str, list[str]], framework: str,
            device: Union[int, str, torch.device], process_group=None, *,
            buffer_size: Optional[int]=None, staging_buffer_size: Optional[int]=None, device_buffer_size: Optional[int]=None, chunk_size: Optional[int]=None, io_depth: Optional[int]=None,
            max_free_mem_usage: Optional[float]=None, load_now: bool = True, copy: bool = True, backend: BackendCandidates = None,
            transfer_backend: Optional[TransferBackend] = None,
            tensor_filter: Optional[list[str]] = None,
            tensor_name_match_mode: Literal["exact", "glob", "regex"] = "glob"):
        """Initialize the safe_open context manager.
        
        See class docstring for detailed parameter descriptions.
        """ 
        self.created_at = time.perf_counter()
        self.loader_handle = None
        matches_tensor = compile_name_matcher(tensor_filter, tensor_name_match_mode)

        if isinstance(filename, str):
            filename = [filename]

        filename.sort()

        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if device.type != "cuda":
            raise ValueError("InstantTensor only supports CUDA devices for now")
        if framework != "pt":
            raise ValueError("InstantTensor only supports pytorch for now")

        self.world_size = 1 if process_group is None else dist.get_world_size(process_group)
        self.rank = 0 if process_group is None else dist.get_rank(process_group)

        self.filename = filename
        self.framework = framework
        self.device = device
        self.device_idx = device.index
        self.process_group = process_group
        if transfer_backend is not None and not isinstance(transfer_backend, TransferBackend):
            raise ValueError("transfer_backend must be a TransferBackend or None")
        self.transfer_backend = transfer_backend

        self.transport = None
        self.tensor_ranges = []
        self.ordered_tensor_metadatas = []
        self.tensor_keep = []
        self.iterated = False
        self.copy = copy
        self.distributed_metadata_read = False
        self._invalidated = False
        self.yielded_bytes = 0

        config = resolve_open_config(
            chunk_size, io_depth,
            max_free_mem_usage, backend, buffer_size=buffer_size,
            staging_buffer_size=staging_buffer_size, device_buffer_size=device_buffer_size,
        )
        self._prepare(config, matches_tensor)
        if load_now:
            self._open()

    @on_loader_device
    def _prepare(self, config, matches_tensor):
        self._determine_io_params(config)

        metadata_started_at = time.perf_counter()

        meta_read_results = self._read_metadata()

        self.file_metadata = None
        for f_idx, (file_metadata, tensor_metadata, tensor_offset) in enumerate(meta_read_results):
            if file_metadata is not None:
                self.file_metadata = file_metadata
            if file_metadata is not None and file_metadata.get("format", "pt") != "pt":
                raise ValueError("InstantTensor only supports pytorch format for now")
            # A typical entry: "model.layers.20.post_attention_layernorm.weight":{"dtype":"BF16","shape":[2880],"data_offsets":[0,5760]}
            ordered_tensor_metadatas = sorted(tensor_metadata.items(), key=lambda kv: kv[1]["data_offsets"][0])
            if not all(ordered_tensor_metadatas[i][1]["data_offsets"][1] == ordered_tensor_metadatas[i+1][1]["data_offsets"][0] for i in range(len(ordered_tensor_metadatas) - 1)):
                raise ValueError("Safetensors data offsets must be contiguous")
            
            self.ordered_tensor_metadatas.extend(ordered_tensor_metadatas)
            for name, metadata in ordered_tensor_metadatas:
                begin, end = metadata["data_offsets"]
                self.tensor_ranges.append((f_idx, tensor_offset + begin, end - begin))
                self.tensor_keep.append(matches_tensor(name))

        self.tensor_name_to_index = {k: i for i, (k, v) in enumerate(self.ordered_tensor_metadatas)}

        self.selected_tensor_count = sum(self.tensor_keep)
        self.total_tensor_size = sum(size for (_, _, size), keep in
                                     zip(self.tensor_ranges, self.tensor_keep) if keep)
        self.metadata_seconds = time.perf_counter() - metadata_started_at

        negotiation_started_at = time.perf_counter()
        self._negotiate_transfer_backend()
        self._negotiate_tensor_selection()
        device_staging = self.backend in (Backend.CUFILE, Backend.FGDS)
        device_budget = self.device_memory_budget // 2 if device_staging else self.device_memory_budget
        staging_budget = device_budget if device_staging else self.host_memory_budget
        sizes = resolve_buffer_sizes(
            self.tensor_ranges, self.tensor_target_ranks, page_size=os.sysconf('SC_PAGE_SIZE'),
            chunk_size=self.chunk_size, io_depth=self.io_depth, max_local_world_size=self.max_local_world_size,
            staging_budget=staging_budget, device_budget=device_budget,
            staging_size=config.staging_buffer_size, device_size=config.device_buffer_size)
        self.staging_buffer_size = sizes.staging
        self.device_buffer_size = self.buffer_size = sizes.device
        self.aligned_maximum_tensor_size = sizes.aligned_maximum_tensor_size
        prepared_at = time.perf_counter()
        self.negotiation_seconds = prepared_at - negotiation_started_at
        self.prepare_seconds = prepared_at - self.created_at

    def _determine_io_params(self, config: OpenConfig):
        chunk_size = config.chunk_size
        io_depth = config.io_depth
        max_free_mem_usage = config.max_free_mem_usage
        backend = config.backend
        backend_candidates = parse_backend_candidates(backend)

        has_hdfs_uri = any(is_hdfs_uri(f) for f in self.filename)
        if has_hdfs_uri and not all(is_hdfs_uri(f) for f in self.filename):
            raise ValueError(
                "All files must use the same storage scheme; cannot mix HDFS URIs and local paths."
            )

        hdfs_only_candidates = (
            backend_candidates is not None
            and all(candidate == Backend.HDFS for candidate in backend_candidates)
        )

        if has_hdfs_uri:
            in_memory = False
            if backend_candidates is None:
                backend_candidates = [Backend.HDFS]
            else:
                backend_candidates = [
                    candidate for candidate in backend_candidates if candidate == Backend.HDFS
                ]
                if not backend_candidates:
                    raise ValueError("HDFS URIs require Backend.HDFS")
        elif hdfs_only_candidates:
            # Plain paths with explicit Backend.HDFS target the default HDFS NameNode;
            # skip local statfs() / tmpfs checks against the host filesystem.
            in_memory = False
        else:
            if backend_candidates is not None:
                backend_candidates = [
                    candidate for candidate in backend_candidates if candidate != Backend.HDFS
                ]
            in_memory = len(self.filename) > 0 and file_in_memory(self.filename[0])
            for filename in self.filename[1:]:
                if file_in_memory(filename) != in_memory:
                    raise ValueError(f"All files must be in the same filesystem. {self.filename[0]} is in memory, but {filename} is not.")

            if backend_candidates is None:
                backend_candidates = default_in_memory_backend if in_memory else default_backend
            elif in_memory:
                backend_candidates = [
                    candidate for candidate in backend_candidates
                    if candidate in available_in_memory_backends
                ]
        if Backend.HDFS in backend_candidates:
            _ensure_hadoop_classpath()
        if max_free_mem_usage is None:
            max_free_mem_usage = 0.5

        resources_started_at = time.perf_counter()
        resources = negotiate_resources(self.process_group, device=self.device,
                                        max_free_mem_usage=max_free_mem_usage)
        self.resources_seconds = time.perf_counter() - resources_started_at
        self.host_memory_budget = resources.avail_mem
        self.cpus = resources.avail_cpus
        self.max_local_world_size = resources.max_local_world_size
        self.device_memory_budget = resources.avail_device_mem
        debug_log("Rank resource limits: CPUs=%d, host_memory=%d bytes, device_memory=%d bytes",
                  self.cpus, self.host_memory_budget, self.device_memory_budget)

        backend_started_at = time.perf_counter()
        backend = negotiate_backend(
            backend_candidates, self.device, self.process_group,
        )
        self.backend_seconds = time.perf_counter() - backend_started_at

        default_cpu_io_depth = max(min(32, self.cpus - 4), 1)
        if chunk_size is None:
            chunk_size = (2 if backend == Backend.MMAP else 8) * 1024 * 1024
        if io_depth is None:
            if backend in (Backend.MMAP, Backend.URING_BUFFERED, Backend.AIO_BUFFERED, Backend.HDFS):
                io_depth = default_cpu_io_depth
            elif backend in (Backend.URING, Backend.AIO):
                io_depth = max(512 // self.max_local_world_size, 3)
            elif backend == Backend.CUFILE:
                io_depth = max(32 // self.max_local_world_size, 1)
            elif backend == Backend.FGDS:
                io_depth = max(16 // self.max_local_world_size, 1)

        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        page_size = os.sysconf("SC_PAGE_SIZE")
        aligned_chunk_size = ((chunk_size + page_size - 1) // page_size) * page_size
        if aligned_chunk_size > MAX_CHUNK_SIZE:
            raise ValueError(
                f"chunk_size must be no greater than {MAX_CHUNK_SIZE} B after page alignment"
            )
        if io_depth <= 0:
            raise ValueError("io_depth must be greater than zero")
        if io_depth > MAX_IO_DEPTH:
            raise ValueError(f"io_depth must not exceed {MAX_IO_DEPTH}")

        self.chunk_size = aligned_chunk_size
        self.io_depth = io_depth
        self.backend = backend

    def _negotiate_tensor_selection(self):
        if self.world_size == 1:
            self.tensor_target_ranks = [[0] if keep else [] for keep in self.tensor_keep]
            return

        # Every rank must agree on the mask length before any rank skips an empty mask.
        tensor_count = len(self.tensor_keep)
        counts = torch.empty(self.world_size, dtype=torch.int64, device=self.device)
        local_count = counts[self.rank:self.rank + 1]
        local_count.fill_(tensor_count)
        dist.all_gather_into_tensor(counts, local_count, group=self.process_group)
        if any(count != tensor_count for count in counts.tolist()):
            raise ValueError("tensor_count differs across ranks")
        if not tensor_count:
            self.tensor_target_ranks = []
            return

        rows = torch.empty((self.world_size, tensor_count), dtype=torch.uint8, device=self.device)
        record = rows[self.rank]
        record.copy_(torch.tensor(self.tensor_keep, dtype=torch.uint8, device=self.device))
        dist.all_gather_into_tensor(rows.view(-1), record, group=self.process_group)
        records = rows.tolist()
        self.tensor_target_ranks = [[rank for rank, record in enumerate(records) if record[tensor_index]]
                                    for tensor_index in range(tensor_count)]

    def _read_metadata(self):
        error = None
        results = None
        filenames = self.filename
        if self.distributed_metadata_read:
            count, remainder = divmod(len(filenames), self.world_size)
            start = count * self.rank + min(self.rank, remainder)
            end = start + count + (self.rank < remainder)
            filenames = filenames[start:end]
        try:
            if filenames:
                use_hdfs = getattr(self, "backend", None) == Backend.HDFS
                reader = (
                    (lambda path: read_safetensors_metadata(path, use_hdfs=True))
                    if use_hdfs
                    else read_safetensors_metadata
                )
                with ThreadPoolExecutor(max_workers=min(16, len(filenames))) as workers:
                    results = list(workers.map(reader, filenames))
            else:
                results = []
        except Exception as exc:
            error = exc
        if self.world_size > 1:
            mode = int(self.distributed_metadata_read)
            status = torch.tensor([int(error is None), mode, -mode], dtype=torch.int32, device=self.device)
            dist.all_reduce(status, op=dist.ReduceOp.MIN, group=self.process_group)
            success, minimum_mode, negative_maximum_mode = status.tolist()
            if minimum_mode != -negative_maximum_mode:
                raise ValueError("distributed_metadata_read must be identical on every rank")
            if not success:
                raise RuntimeError("Safetensors metadata could not be read on every rank") from error
            if self.distributed_metadata_read:
                records = [None] * self.world_size
                dist.all_gather_object(records, results, group=self.process_group)
                results = [item for record in records for item in record]
        elif error is not None:
            raise error
        return results

    def _check_open_params(self):
        if self.world_size == 1:
            return

        # File offsets can exceed 4 GiB. Hash uint64 values in a fixed byte order.
        ranges = array.array('Q', (value for region in self.tensor_ranges for value in region))
        if sys.byteorder != 'little':
            ranges.byteswap()
        values = [os.sysconf('SC_PAGE_SIZE'), self.device_buffer_size, self.staging_buffer_size,
                  self.aligned_maximum_tensor_size, self.chunk_size, self.io_depth,
                  self.backend.value, self.transfer_backend.value]
        values.extend(struct.unpack('<4q', hashlib.sha256(ranges.tobytes()).digest()))
        rows = torch.empty((self.world_size, len(values)), dtype=torch.int64, device=self.device)
        record = rows[self.rank]
        record.copy_(torch.tensor(values, dtype=torch.int64, device=self.device))
        dist.all_gather_into_tensor(rows.view(-1), record, group=self.process_group)
        records = rows.tolist()
        fields = [('page_size', 0, 1), ('device_buffer_size', 1, 2), ('staging_buffer_size', 2, 3),
                  ('aligned_maximum_tensor_size', 3, 4), ('chunk_size', 4, 5), ('io_depth', 5, 6),
                  ('backend', 6, 7), ('transfer_backend', 7, 8), ('tensor_ranges', 8, 12)]
        mismatched = [name for row in records[1:] if row != records[0]
                      for name, start, end in fields if row[start:end] != records[0][start:end]]
        if mismatched:
            raise ValueError('Loader open parameters differ across ranks: ' + ', '.join(dict.fromkeys(mismatched)))

    def _negotiate_transfer_backend(self):
        if self.world_size == 1:
            self.transfer_backend = TransferBackend.NCCL_TWO_SIDED
            return

        requested = self.transfer_backend.value if self.transfer_backend else 0
        local_host_rma = 0
        query_error = None
        if self.transfer_backend != TransferBackend.NCCL_TWO_SIDED:
            try:
                communicator = self.process_group._get_backend(self.device)._comm_ptr()
                unavailable_reason = _C.nccl_one_sided_unavailable_reason(communicator)
                local_host_rma = int(not unavailable_reason)
            except Exception as error:
                # Report a query failure only after all peers have entered the gather.
                local_host_rma = -1
                query_error = error

        # Explicit two-sided requests skip the RMA query but still participate in agreement.
        statuses = torch.empty((self.world_size, 2), dtype=torch.int32, device=self.device)
        local_status = statuses[self.rank]
        local_status.copy_(torch.tensor([requested, local_host_rma], dtype=torch.int32, device=self.device))
        dist.all_gather_into_tensor(statuses.view(-1), local_status, group=self.process_group)
        requests, host_rma_by_rank = statuses.T.tolist()
        if any(backend != requested for backend in requests):
            raise ValueError("transfer_backend differs across ranks")
        if self.transfer_backend == TransferBackend.NCCL_TWO_SIDED:
            return
        if -1 in host_rma_by_rank:
            rank = host_rma_by_rank.index(-1)
            raise RuntimeError(f"Failed to query NCCL communicator properties on rank {rank}") from query_error
        if self.transfer_backend is None:
            self.transfer_backend = (TransferBackend.NCCL_ONE_SIDED if all(host_rma_by_rank)
                                     else TransferBackend.NCCL_TWO_SIDED)
        elif not all(host_rma_by_rank):
            raise RuntimeError(unavailable_reason or "NCCL host RMA is unavailable on another rank")

    @on_loader_device
    def _open(self):
        open_started_at = time.perf_counter()
        self.borrowed_stream = None
        self.trace = None
        if self.world_size > 1:
            self.transport = Transport(self.process_group, self.device)
        transport = self.transport
        try:
            if transport is not None:
                debug_log("Using transfer backend %s", self.transfer_backend.name)
                debug_log("TCP control listener: %s", transport.endpoints[self.rank])
            if directory := env_trace_dir():
                from instanttensor.trace._recorder import TraceSession
                self.trace = TraceSession(directory, transport)

            self._check_open_params()
            self.loader_handle = _C.Loader(
                self.filename, self.device_idx, self.rank, self.world_size,
                transport.communicator if transport else 0,
                self.staging_buffer_size, self.device_buffer_size, self.aligned_maximum_tensor_size,
                self.chunk_size, self.io_depth, self.backend.value, self.tensor_ranges,
                self.tensor_target_ranks, self.trace is not None, self.transfer_backend.value,
                transport.listener.fileno() if transport else -1,
                transport.magic if transport else 0,
                transport.endpoints if transport else [],
                transport.backend.abort if transport else None)
        finally:
            if transport is not None and self.loader_handle is None:
                transport.listener.close()
        self.open_seconds = time.perf_counter() - open_started_at

    def __enter__(self) -> 'safe_open':
        if self.loader_handle is None:
            self._open()
        self.load_started_at = time.perf_counter()
        return self

    def __del__(self):
        if getattr(self, 'loader_handle', None) is not None and not self._invalidated:
            self._close()

    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        self._close()

    @on_loader_device
    def _close(self):
        if self._invalidated:
            return
        self._invalidated = True
        try:
            stream = torch.cuda.current_stream(self.device)
            if self.borrowed_stream is not None and self.borrowed_stream != stream:
                self.borrowed_stream.synchronize()
            stream.synchronize()
            if self.trace is not None:
                self.trace.finish_user()
            load_finished_at = time.perf_counter()
        finally:
            try:
                self.loader_handle.close()
            finally:
                # The TCP worker borrows the fd until native close joins it.
                if self.transport is not None:
                    self.transport.listener.close()

        closed_at = time.perf_counter()
        if self.trace is not None:
            self.trace.write(self)
        if env_debug():
            total_seconds = closed_at - self.created_at
            prepare_seconds = self.prepare_seconds
            open_seconds = getattr(self, "open_seconds", float("nan"))
            load_started_at = getattr(self, "load_started_at", float("nan"))
            load_seconds = load_finished_at - load_started_at
            close_seconds = closed_at - load_finished_at
            # Exclude preparation and open work from caller delays.
            outside_seconds = max(load_started_at - self.created_at
                                  - prepare_seconds - open_seconds, 0.0)
            debug_log(
                "Time: total=%.2fs, prepare=%.2fs, outside=%.2fs, open=%.2fs, load=%.2fs, close=%.2fs",
                total_seconds,
                prepare_seconds,
                outside_seconds,
                open_seconds,
                load_seconds,
                close_seconds,
            )
            debug_log(
                "Prepare time: resources=%.2fs, backend=%.2fs, metadata=%.2fs, negotiation=%.2fs",
                self.resources_seconds,
                self.backend_seconds,
                self.metadata_seconds,
                self.negotiation_seconds,
            )
            debug_log(
                "Throughput: total=%.2fGB/s, load=%.2fGB/s, yielded=%d B",
                self.yielded_bytes * 1e-9 / total_seconds,
                self.yielded_bytes * 1e-9 / load_seconds,
                self.yielded_bytes,
            )

    def tensors(self) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Iterate over all tensors in the safetensors file(s).

        Yields ``(name, tensor)`` pairs in readiness order.
        The order can differ between ranks and between runs.

        Note:
            With ``copy=False``, use the view only for reading during this
            iteration. The loader synchronizes the CUDA stream current at
            delivery before reusing the buffer. Finish reads on other streams
            before advancing the iterator or exiting the context.
        """
        if self._invalidated:
            raise RuntimeError("tensors() called after safe_open context exited")
        if self.iterated:
            raise RuntimeError("tensors() can only be called once")
        self.iterated = True
        for _ in range(self.selected_tensor_count):
            tensor_index, capsule = self.loader_handle.next()
            name, metadata = self.ordered_tensor_metadatas[tensor_index]
            dtype = safetensors_to_torch_dtype[metadata["dtype"]]
            view = torch.from_dlpack(capsule)
            stream = torch.cuda.current_stream(self.device)
            if self.copy:
                view = view.clone()
                stream.synchronize()
                self.loader_handle.release(tensor_index)
            else:
                # Keep the native allocation alive while the caller reads it.
                self.borrowed_stream = stream
            tensor = view.view(dtype).view(torch.Size(metadata["shape"]))
            self.yielded_bytes += tensor.numel() * tensor.element_size()
            if self.trace is not None:
                self.trace.deliver(tensor_index)
            yield name, tensor
            if self._invalidated:
                raise RuntimeError("tensors() called after safe_open context exited")
            if self.trace is not None:
                resumed = time.monotonic_ns()
            if self.borrowed_stream is not None:
                stream.synchronize()
            if self.trace is not None:
                self.trace.finish_user(resumed)
            if self.borrowed_stream is not None:
                self.loader_handle.release(tensor_index)
                self.borrowed_stream = None

    def keys(self) -> list[str]:
        """Safetensors-compatible API: get the names of all tensors in the safetensors file(s).
        
        This is an alias for ``offset_keys()`` that returns tensor names in the
        order they appear in the file (by offset).
        
        Returns:
            A list of tensor names (keys) in the order they appear in the file.
        
        Example:
            >>> with safe_open("model.safetensors", framework="pt", device=0) as f:
            ...     tensor_names = f.keys()
            ...     print(f"Found {len(tensor_names)} tensors")
            ...     for name in tensor_names:
            ...         tensor = f.get_tensor(name)
        """
        return self.offset_keys()

    def metadata(self) -> dict:
        """Safetensors-compatible API: get the file-level metadata from the safetensors file(s).
        
        This method returns the special non-tensor information stored in the
        safetensors file header (under the ``"__metadata__"`` key).
        
        Returns:
            A dictionary containing file-level metadata, or ``None`` if no
            metadata is present in the file.
        
        Example:
            >>> with safe_open("model.safetensors", framework="pt", device=0) as f:
            ...     meta = f.metadata()
            ...     if meta:
            ...         print(f"File format: {meta.get('format', 'pt')}")
        """
        return dict(self.file_metadata)

    def offset_keys(self) -> list[str]:
        """Safetensors-compatible API: get the names of all tensors, ordered by their offset in the file.
        
        This method returns tensor names in the order they appear in the
        safetensors file(s), sorted by their data offset. This order is
        independent of ``tensor_filter`` and the readiness order used by ``tensors()``.
        
        Returns:
            A list of tensor names (keys) ordered by their data offset in
            the file(s).
        
        Example:
            >>> with safe_open("model.safetensors", framework="pt", device=0) as f:
            ...     keys = f.offset_keys()
        """
        return [key for key, _ in self.ordered_tensor_metadatas]

    def get_tensor_metadata(self, name: str) -> tuple[torch.dtype, torch.Size]:
        """Get the metadata (dtype and shape) of a specific tensor by name from the safetensors file(s).
        
        This method provides compatibility with the safetensors library API.
        It retrieves the metadata of a single tensor by its name.
        
        Args:
            name: The name/key of the tensor to retrieve metadata for.
        
        Returns:
            A tuple containing the dtype and shape of the tensor.

        Example:
            >>> with safe_open("model.safetensors", framework="pt", device=0) as f:
            ...     tensor_names = f.keys()
            ...     for name in tensor_names:
            ...         dtype, shape = f.get_tensor_metadata(name)
            ...         print(f"Tensor {name} has dtype {dtype} and shape {shape}")
        """
        tensor_metadata = self.ordered_tensor_metadatas[self.tensor_name_to_index[name]][1]
        torch_dtype = safetensors_to_torch_dtype.get(tensor_metadata["dtype"], None)
        if torch_dtype is None:
            raise ValueError(f"Unsupported safetensors dtype: {tensor_metadata['dtype']}")
        return torch_dtype, torch.Size(tensor_metadata["shape"])
