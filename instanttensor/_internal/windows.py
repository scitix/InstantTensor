from weakref import finalize

import torch

from instanttensor import _C
from .loader import (
    Backend, parse_backend_candidates, read_safetensors_metadata,
    recommended_buffer_size_for_tensors, required_buffer_size_for_io, safe_open as BaseLoader,
)


class safe_open(BaseLoader):
    """Load tensors through the shared C++ loader with overlapped Win32 reads."""

    @staticmethod
    def _validate_target(device, process_group):
        if device.type not in ("cpu", "cuda"):
            raise ValueError("InstantTensor on Windows supports CPU and CUDA devices")
        if process_group is not None:
            raise ValueError("The Windows backend does not support distributed loading")

    def _determine_io_params(self, config):
        for name in ("buffer_size", "concurrency", "max_free_mem_usage"):
            if getattr(config, name) is not None:
                raise ValueError(f"{name} is not supported by the Windows backend")
        self.backend = (parse_backend_candidates(config.backend) or [Backend.IOCP_BUFFERED])[0]
        self.concurrency = 0
        default_chunk_size = (16 if self.backend == Backend.IOCP else 8) * 1024 * 1024
        self.chunk_size = default_chunk_size if config.chunk_size is None else config.chunk_size
        if not isinstance(self.chunk_size, int) or not 0 < self.chunk_size <= _C.MAX_CHUNK_SIZE:
            raise ValueError(f"chunk_size must be between 1 and {_C.MAX_CHUNK_SIZE} bytes")
        self.io_depth = 4 if config.io_depth is None else config.io_depth
        if not isinstance(self.io_depth, int) or not 1 <= self.io_depth <= _C.MAX_IO_DEPTH:
            raise ValueError(f"io_depth must be between 1 and {_C.MAX_IO_DEPTH}")

    def _read_metadata(self):
        return [read_safetensors_metadata(path) for path in self.filename]

    def _finalize_buffer_size(self, buffer_size):
        required = required_buffer_size_for_io(self.chunk_size, self.io_depth, self.world_size)
        recommended = recommended_buffer_size_for_tensors(self.tensor_sizes)
        self.buffer_size = min(self.total_tensor_size, max(required, recommended))

    def _open(self):
        if self._invalidated:
            raise RuntimeError("Cannot reopen a closed safe_open context")
        if self.device.type == "cpu":
            self.device_idx = -1
        elif self.device_idx is None:
            self.device_idx = torch.cuda.current_device()
            self.device = torch.device("cuda", self.device_idx)
        super()._open()
        self._close = finalize(self, _C.close, self.loader_handle)

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if self.device.type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()
        finally:
            self._invalidated = True
            self.loader_handle = None
            self._close()
