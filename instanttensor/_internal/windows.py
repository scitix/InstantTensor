import math
from itertools import compress, pairwise

import torch

from instanttensor import _C
from .loader import (
    Backend, parse_backend_candidates, read_safetensors_metadata,
    safe_open as BaseLoader, safetensors_to_torch_dtype,
)


class safe_open(BaseLoader):
    """Load selected tensors through native buffered Win32 reads."""

    @staticmethod
    def _validate_target(device, process_group):
        if device.type not in ("cpu", "cuda"):
            raise ValueError("InstantTensor on Windows supports CPU and CUDA devices")
        if process_group is not None:
            raise ValueError("The Windows backend does not support distributed loading")

    def _determine_io_params(self, config):
        for name in ("buffer_size", "concurrency", "io_depth", "max_free_mem_usage"):
            if getattr(config, name) is not None:
                raise ValueError(f"{name} is not supported by the Windows backend")
        self.backend = (parse_backend_candidates(config.backend) or [Backend.WIN32])[0]
        self.chunk_size = 8 * 1024 * 1024 if config.chunk_size is None else config.chunk_size
        if not isinstance(self.chunk_size, int) or not 0 < self.chunk_size <= 0xffffffff:
            raise ValueError("chunk_size must be between 1 and 4294967295 bytes")

    def _read_metadata(self):
        return [read_safetensors_metadata(path) for path in self.filename]

    def _prepare_open(self, buffer_size, tensor_filter):
        # Skip the end sentinel between shards; tensor_keep has one entry per tensor.
        starts = ((i, start) for (i, start), (j, _) in pairwise(self.tensor_offsets) if i == j)
        self._locations = compress(starts, self.tensor_keep)

    def _open(self):
        if self._invalidated:
            raise RuntimeError("Cannot reopen a closed safe_open context")
        self.loader_handle = [_C.open_file(path) for path in self.filename]

    def __exit__(self, exc_type, exc_value, traceback):
        self._invalidated = True
        self.loader_handle = None

    def tensors(self):
        if self._invalidated:
            raise RuntimeError("tensors() called after safe_open context exited")
        if self.loader_handle is None:
            raise RuntimeError("tensors() requires an open safe_open context")
        if self.iterated:
            raise RuntimeError("tensors() can only be called once")
        self.iterated = True
        for (name, meta), size, (i, offset) in zip(self.ordered_tensor_metadatas, self.tensor_sizes, self._locations):
            if self._invalidated:
                raise RuntimeError("tensors() called after safe_open context exited")
            dtype = safetensors_to_torch_dtype.get(meta["dtype"])
            if dtype is None:
                raise ValueError(f"Unsupported safetensors dtype: {meta['dtype']}")
            shape = meta["shape"]
            if (meta["data_offsets"][0] < 0 or any(not isinstance(n, int) or n < 0 for n in shape)
                    or math.prod(shape) * dtype.itemsize != size):
                raise ValueError(f"Invalid tensor shape or byte range for {name!r}")
            data = _C.read_at(self.loader_handle[i], offset, size, self.chunk_size)
            if size:
                # The writable bytearray is owned by the tensor; no file view or ring is reused.
                tensor = torch.frombuffer(data, dtype=dtype).view(shape).to(self.device)
            else:
                tensor = torch.empty(shape, dtype=dtype, device=self.device)
            self.yielded_bytes += size
            yield name, tensor
