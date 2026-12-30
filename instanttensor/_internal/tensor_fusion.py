"""Fuse contiguous tensors in file order before assigning work to ranks."""
from instanttensor._C import FusedTensor, MAX_TENSOR_ALIGNMENT


def fuse_tensor_io(ranges, target_ranks, element_sizes, *, chunk_size, page_size,
                   staging_limit, device_limit, reserved_device_buffer_count):
    max_tensor_size = max((r[2] for r, targets in zip(ranges, target_ranks) if targets), default=0)
    # Leave one shared alignment unit and enough space for every forwarding phase.
    buffer_limit = max(0, device_limit - MAX_TENSOR_ALIGNMENT) // reserved_device_buffer_count
    buffer_limit -= buffer_limit % MAX_TENSOR_ALIGNMENT
    size_limit = min(max_tensor_size + 2 * chunk_size, buffer_limit)
    staging_limit = max(0, staging_limit) // page_size * page_size

    # Accumulate small tensors up to the first chunk boundary. Keep filtered
    # entries as barriers so original IDs stay contiguous within each group.
    groups = []
    for i, ((file_index, offset, size), ranks, width) in enumerate(zip(ranges, target_ranks, element_sizes)):
        tensor = FusedTensor(file_index, offset, size, ranks, i, width)
        if (groups and groups[-1].size < chunk_size and size < chunk_size
                and groups[-1].try_fuse(tensor, size_limit, staging_limit)):
            continue
        groups.append(tensor)

    # Prefer the left neighbor for short remainders. A large tensor can
    # absorb a short group on each side, but two full groups stay separate.
    fused_tensors = []
    for group in groups:
        if (fused_tensors and min(fused_tensors[-1].size, group.size) < chunk_size
                and fused_tensors[-1].try_fuse(group, size_limit, staging_limit)):
            continue
        fused_tensors.append(group)
    return fused_tensors
