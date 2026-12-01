"""Byte budgets for the independent staging and final-device pools."""
from dataclasses import dataclass
from fractions import Fraction


# Match the native pool alignment and use the byte-weighted 90th percentile.
tensor_alignment = 16
staging_byte_quantile = Fraction(9, 10)


@dataclass(frozen=True)
class BufferSizes:
    staging: int
    device: int
    aligned_maximum_tensor_size: int


def resolve_buffer_sizes(ranges, target_ranks, *, page_size, chunk_size, io_depth,
                         staging_budget, device_budget, staging_size, device_size):
    selected = [(offset, size) for (_, offset, size), ranks in zip(ranges, target_ranks) if ranks]
    sizes = sorted(size for _, size in selected)
    maximum = max(sizes, default=0)
    maximum_aligned = (maximum + tensor_alignment - 1) // tensor_alignment * tensor_alignment
    staging_minimum = max(
        (((offset % page_size + size + page_size - 1) // page_size * page_size)
         if size else 0 for offset, size in selected), default=0)
    total = sum(sizes)
    quantile_threshold = staging_byte_quantile * total
    cumulative = quantile = 0
    for size in sizes:
        cumulative += size
        if cumulative >= quantile_threshold:
            quantile = size
            break
    if staging_size is None:
        recommended = max(staging_minimum, 2 * quantile, quantile + io_depth * chunk_size) if total else 0
        staging_size = min((recommended + page_size - 1) // page_size * page_size,
                           staging_budget // page_size * page_size)
    if device_size is None:
        shared = min(512 << 20, device_budget - 2 * maximum_aligned) if total else 0
        device_size = 2 * maximum_aligned + shared
    if staging_size < staging_minimum or staging_size < 0:
        raise ValueError(f"staging_buffer_size must be at least {staging_minimum} B")
    if device_size < 2 * maximum_aligned or device_size < 0:
        raise ValueError(f"device_buffer_size must be at least {2 * maximum_aligned} B for b0 and b1")
    if staging_size > staging_budget:
        raise ValueError("staging_buffer_size exceeds its resource budget")
    if device_size > device_budget:
        raise ValueError("device_buffer_size exceeds its resource budget")
    return BufferSizes(staging_size, device_size, maximum_aligned)
