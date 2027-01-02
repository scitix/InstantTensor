"""Byte budgets for the independent staging and final-device pools."""
from dataclasses import dataclass

from instanttensor import _C

from . import constants


@dataclass(frozen=True)
class BufferSizes:
    staging: int
    device: int
    aligned_max_fused_tensor_size: int


def resolve_buffer_sizes(fused_tensors, *, rank, world_size, page_size, chunk_size, io_depth, max_local_world_size,
                         reserved_device_buffer_count, staging_budget, device_budget, staging_size, device_size):
    selected = [(t.file_offset, t.size) for t in fused_tensors if t.target_ranks]
    sizes = sorted(size for _, size in selected)
    maximum = sizes[-1] if sizes else 0
    alignment = constants.MAX_TENSOR_ALIGNMENT
    alignment_units = max(1, (maximum + alignment - 1) // alignment)
    maximum_aligned = alignment_units * alignment
    staging_minimum = page_size
    for offset, size in selected:
        if size:
            padded_size = (offset % page_size + size + page_size - 1) // page_size * page_size
            staging_minimum = max(staging_minimum, padded_size)
    total = sum(sizes)
    quantile_threshold = int(constants.STAGING_BYTE_QUANTILE * total)
    cumulative = quantile = 0
    for size in sizes:
        cumulative += size
        if cumulative >= quantile_threshold:
            quantile = size
            break
    if staging_size is None:
        if total:
            per_rank_cap = constants.STAGING_CAP_PER_NODE // max_local_world_size // page_size * page_size
            expected_bytes = total if world_size == 1 else _C.estimate_load_bytes(fused_tensors, world_size)[rank]
            load_cap = int(constants.STAGING_LOAD_FRACTION * expected_bytes) // page_size * page_size
            recommended = max(staging_minimum, min(max(quantile, chunk_size) * io_depth, per_rank_cap, load_cap))
            staging_size = min((recommended + page_size - 1) // page_size * page_size,
                               staging_budget // page_size * page_size)
        else:
            staging_size = staging_minimum
    reserved_bytes = reserved_device_buffer_count * maximum_aligned
    if device_size is None:
        if device_budget < reserved_bytes + alignment:
            raise ValueError(f"device_buffer_size requires a resource budget of at least {reserved_bytes + alignment} B")
        shared = min(constants.DEFAULT_SHARED_DEVICE_BUFFER_SIZE, device_budget - reserved_bytes) if total else alignment
        shared = shared // alignment * alignment
        device_size = reserved_bytes + shared
    if staging_size < staging_minimum:
        raise ValueError(f"staging_buffer_size must be at least {staging_minimum} B")
    if device_size < reserved_bytes + alignment:
        raise ValueError(f"device_buffer_size must be at least {reserved_bytes + alignment} B for "
                         f"{reserved_device_buffer_count} reserved regions plus {alignment} B of shared capacity")
    if staging_size > staging_budget:
        raise ValueError("staging_buffer_size exceeds its resource budget")
    if device_size > device_budget:
        raise ValueError("device_buffer_size exceeds its resource budget")
    if staging_size % page_size:
        raise ValueError(f"staging_buffer_size must be a multiple of {page_size} B")
    if device_size % alignment:
        raise ValueError(f"device_buffer_size must be a multiple of {alignment} B")
    return BufferSizes(staging_size, device_size, maximum_aligned)
