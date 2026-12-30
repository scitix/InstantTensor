"""Plan contiguous reads in file order before assigning work to ranks."""
from dataclasses import dataclass

from instanttensor._C import TENSOR_ALIGNMENT


@dataclass
class IOTask:
    first_tensor_id: int
    tensor_count: int
    file_index: int
    file_offset: int
    size: int
    target_ranks: list[int]

    def members(self):
        return range(self.first_tensor_id, self.first_tensor_id + self.tensor_count)


def plan_io_tasks(ranges, target_ranks, *, chunk_size, page_size, staging_limit,
                  device_limit, reserved_region_count):
    maximum = max((r[2] for r, targets in zip(ranges, target_ranks) if targets), default=0)
    # Keep one shared alignment unit and enough space for every forwarding phase.
    region_limit = (device_limit - TENSOR_ALIGNMENT) // reserved_region_count
    region_limit -= region_limit % TENSOR_ALIGNMENT
    limit = min(max(maximum, 3 * chunk_size), region_limit)
    staging_limit = staging_limit // page_size * page_size

    def can_join(left, right):
        return (left.file_index == right.file_index
                and left.file_offset + left.size == right.file_offset
                and left.size % TENSOR_ALIGNMENT == 0
                and left.target_ranks and left.target_ranks == right.target_ranks
                and left.size + right.size <= limit
                and left.file_offset % page_size + left.size + right.size <= staging_limit)

    # First form full groups from small tensors. Keep filtered entries as
    # boundaries so original tensor IDs remain contiguous within each group.
    groups = []
    for i, ((file_index, offset, size), targets) in enumerate(zip(ranges, target_ranks)):
        task = IOTask(i, 1, file_index, offset, size, targets)
        if groups and groups[-1].size < chunk_size and size < chunk_size and can_join(groups[-1], task):
            groups[-1].size += size
            groups[-1].tensor_count += 1
        else:
            groups.append(task)

    # Absorb a short remainder into its left neighbor when possible, otherwise
    # into the next group. Never join two already-full groups.
    tasks = []
    for task in groups:
        if tasks and min(tasks[-1].size, task.size) < chunk_size and can_join(tasks[-1], task):
            tasks[-1].size += task.size
            tasks[-1].tensor_count += task.tensor_count
        else:
            tasks.append(task)
    return tasks
