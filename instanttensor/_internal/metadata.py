import fnmatch
import json
import os
import re
from typing import Callable, Literal, Optional

import torch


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


def read_safetensors_metadata(filename: str) -> tuple:
    """Read the safetensors metadata from a file.

    This function reads the header metadata from a safetensors file, which
    contains information about the tensors stored in the file.

    Args:
        filename: Path to the safetensors file to read.

    Returns:
        A tuple containing:
            - file_metadata (``dict`` or ``None``): File-level metadata if present
            - tensor_metadata (``dict``): Dictionary mapping tensor names to their
              metadata (shape, dtype, offsets, etc.)
            - header_size (``int``): Size of the metadata header in bytes (including the 8 bytes of metadata size)

    Raises:
        FileNotFoundError: If the specified file does not exist.
        ValueError: If the file format is invalid.

    Example:
        >>> file_meta, tensor_meta, header_size = read_safetensors_metadata("model.safetensors")
        >>> print(f"Found {len(tensor_meta)} tensors")
        >>> print(f"Header size: {header_size} bytes")
    """
    with open(filename, "rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        if file_size < 8:
            raise ValueError(
                f"Invalid safetensors file {filename!r}: file size {file_size} B "
                "is smaller than the 8-byte metadata length field"
            )

        metadata_size_bytes = f.read(8)
        metadata_size = int.from_bytes(metadata_size_bytes, "little")
        header_size = 8 + metadata_size
        if file_size < header_size:
            raise ValueError(
                f"Invalid safetensors file {filename!r}: file size {file_size} B "
                f"is smaller than the metadata header size {header_size} B"
            )

        metadata_str = f.read(metadata_size).decode("utf-8")
        tensor_metadata = json.loads(metadata_str)
        file_metadata = tensor_metadata.pop("__metadata__", None)

        if not tensor_metadata:
            raise ValueError(
                f"Invalid safetensors file {filename!r}: no tensor metadata found"
            )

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


class TensorMetadata:
    def _index_metadata(self, results, matches_tensor):
        self.ordered_tensor_metadatas = []
        self.tensor_offsets = []
        self.tensor_keep = []
        self.file_metadata = None
        for f_idx, (file_metadata, tensor_metadata, tensor_offset) in enumerate(results):
            if file_metadata is not None:
                self.file_metadata = file_metadata
            if file_metadata is not None and file_metadata.get("format", "pt") != "pt":
                raise ValueError("InstantTensor only supports pytorch format for now")
            # A typical entry: "model.layers.20.post_attention_layernorm.weight":{"dtype":"BF16","shape":[2880],"data_offsets":[0,5760]}
            ordered_tensor_metadatas = sorted(tensor_metadata.items(), key=lambda kv: kv[1]["data_offsets"][0])
            if not all(ordered_tensor_metadatas[i][1]["data_offsets"][1] == ordered_tensor_metadatas[i+1][1]["data_offsets"][0] for i in range(len(ordered_tensor_metadatas) - 1)):
                raise ValueError("Safetensors data offsets must be contiguous")

            self.tensor_offsets.extend([(f_idx, v["data_offsets"][0] + tensor_offset) for k, v in ordered_tensor_metadatas] + [(f_idx, ordered_tensor_metadatas[-1][1]["data_offsets"][1] + tensor_offset)])
            for name, metadata in ordered_tensor_metadatas:
                keep = matches_tensor(name)
                self.tensor_keep.append(keep)
                if keep:
                    self.ordered_tensor_metadatas.append((name, metadata))

        self.tensor_name_to_index = {k: i for i, (k, v) in enumerate(self.ordered_tensor_metadatas)}

        self.tensor_sizes = [v["data_offsets"][1] - v["data_offsets"][0] for k, v in self.ordered_tensor_metadatas]
        self.total_tensor_size = sum(self.tensor_sizes)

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

    def metadata(self) -> Optional[dict]:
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
        return None if self.file_metadata is None else dict(self.file_metadata)

    def offset_keys(self) -> list[str]:
        """Safetensors-compatible API: get the names of all tensors, ordered by their offset in the file.

        This method returns tensor names in the order they appear in the
        safetensors file(s), sorted by their data offset. This is the order
        in which tensors should be retrieved using ``get_tensor()`` for optimal
        performance.

        Returns:
            A list of tensor names (keys) ordered by their data offset in
            the file(s).

        Example:
            >>> with safe_open("model.safetensors", framework="pt", device=0) as f:
            ...     # Get keys in offset order
            ...     keys = f.offset_keys()
            ...     for key in keys:
            ...         tensor = f.get_tensor(key)  # Must be in this order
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
