"""Fuse contiguous tensors in file order before assigning work to ranks."""
from instanttensor._C import FusedTensor

from . import constants


def fuse_tensor_io(ranges, target_ranks, element_sizes, *, chunk_size, page_size,
                   staging_limit, device_limit, reserved_device_buffer_count):
    target_fuse_size = chunk_size * constants.TARGET_FUSE_CHUNKS
    max_tensor_size = max((r[2] for r, targets in zip(ranges, target_ranks) if targets), default=0)
    # Leave one shared alignment unit and enough space for every forwarding phase.
    buffer_limit = max(0, device_limit - constants.MAX_TENSOR_ALIGNMENT) // reserved_device_buffer_count
    buffer_limit -= buffer_limit % constants.MAX_TENSOR_ALIGNMENT
    size_limit = min(max_tensor_size + 2 * target_fuse_size, buffer_limit)
    staging_limit = max(0, staging_limit) // page_size * page_size

    # Accumulate adjacent tensors until the group reaches the target size. Keep filtered
    # entries as barriers so original IDs stay contiguous within each group.
    groups = []
    for i, ((file_index, offset, size), ranks, width) in enumerate(zip(ranges, target_ranks, element_sizes)):
        tensor = FusedTensor(file_index, offset, size, ranks, i, width)
        if (groups and groups[-1].size < target_fuse_size and size < target_fuse_size
                and groups[-1].try_fuse(tensor, size_limit, staging_limit)):
            continue
        groups.append(tensor)

    # Prefer the left neighbor for short remainders. A large tensor can
    # absorb a short group on each side, but two full groups stay separate.
    fused_tensors = []
    for group in groups:
        if (fused_tensors and min(fused_tensors[-1].size, group.size) < target_fuse_size
                and fused_tensors[-1].try_fuse(group, size_limit, staging_limit)):
            continue
        fused_tensors.append(group)
    return fused_tensors
