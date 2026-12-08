import math
import os
from enum import Enum
from itertools import compress

import torch

from instanttensor import _C
from .metadata import TensorMetadata, compile_name_matcher, read_safetensors_metadata, safetensors_to_torch_dtype


class Backend(Enum):
    WIN32 = "WIN32"


class BackendPolicy(Enum):
    BUFFERED = "BUFFERED"


class safe_open(TensorMetadata):
    """Load selected tensors through native buffered Win32 reads."""

    def __init__(self, filename, framework, device, process_group=None, *,
                 buffer_size=None, chunk_size=None, concurrency=None, io_depth=None,
                 max_free_mem_usage=None, load_now=True, copy=True, backend=None,
                 tensor_filter=None, tensor_name_match_mode="glob"):
        if framework != "pt":
            raise ValueError("InstantTensor only supports pytorch")
        if process_group is not None:
            raise ValueError("The Windows backend does not support distributed loading")
        for name, value in (("buffer_size", buffer_size), ("concurrency", concurrency),
                            ("io_depth", io_depth), ("max_free_mem_usage", max_free_mem_usage)):
            if value is not None or f"INSTANTTENSOR_{name.upper()}" in os.environ:
                raise ValueError(f"{name} is not supported by the Windows backend")
        if backend is None:
            names = os.environ.get("INSTANTTENSOR_BACKEND", "WIN32").split(",")
            if any(name.strip() not in ("WIN32", "BUFFERED") for name in names):
                raise ValueError("Windows supports only WIN32 and BUFFERED")
        else:
            candidates = backend if isinstance(backend, list) else [backend]
            if not candidates or any(b not in (Backend.WIN32, BackendPolicy.BUFFERED) for b in candidates):
                raise ValueError("Windows supports only Backend.WIN32 and BackendPolicy.BUFFERED")
        self.backend = Backend.WIN32
        self.chunk_size = (int(os.environ.get("INSTANTTENSOR_CHUNK_SIZE", 8 * 1024 * 1024))
                           if chunk_size is None else chunk_size)
        if not isinstance(self.chunk_size, int) or not 0 < self.chunk_size <= 0xffffffff:
            raise ValueError("chunk_size must be between 1 and 4294967295 bytes")
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("InstantTensor on Windows supports CPU and CUDA devices")

        matches = compile_name_matcher(tensor_filter, tensor_name_match_mode)
        self.filename = [filename] if isinstance(filename, str) else sorted(filename)
        self._index_metadata(map(read_safetensors_metadata, self.filename), matches)
        self._files = None
        self._closed = False
        self.iterated = False
        if load_now:
            self._open()

    def _open(self):
        self._files = [_C.open_file(path) for path in self.filename]

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Cannot reopen a closed safe_open context")
        if self._files is None:
            self._open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._closed = True
        self._files = None

    def tensors(self):
        if self._files is None:
            raise RuntimeError("tensors() requires an open safe_open context")
        if self.iterated:
            raise RuntimeError("tensors() can only be called once")
        self.iterated = True
        # A change in file index separates a shard's end sentinel from the next shard.
        spans = ((i, start, end - start) for (i, start), (j, end) in
                 zip(self.tensor_offsets, self.tensor_offsets[1:]) if i == j)
        for (name, meta), (i, offset, size) in zip(self.ordered_tensor_metadatas,
                                                   compress(spans, self.tensor_keep)):
            if self._closed:
                raise RuntimeError("tensors() called after safe_open context exited")
            dtype = safetensors_to_torch_dtype.get(meta["dtype"])
            if dtype is None:
                raise ValueError(f"Unsupported safetensors dtype: {meta['dtype']}")
            shape = meta["shape"]
            if (meta["data_offsets"][0] < 0 or any(not isinstance(n, int) or n < 0 for n in shape)
                    or math.prod(shape) * dtype.itemsize != size):
                raise ValueError(f"Invalid tensor shape or byte range for {name!r}")
            data = _C.read_at(self._files[i], offset, size, self.chunk_size)
            if size:
                # The writable bytearray is owned by the tensor; no file view or ring is reused.
                tensor = torch.frombuffer(data, dtype=dtype).view(shape).to(self.device)
            else:
                tensor = torch.empty(shape, dtype=dtype, device=self.device)
            yield name, tensor
