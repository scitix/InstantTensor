import os

import pytest
import torch

from instanttensor import Backend, safe_open
from instanttensor._internal.io_tasks import plan_io_tasks
from instanttensor.trace._collect import collect


def plan(sizes, *, targets=None, staging=1 << 30, device=1 << 30, offset=0):
    ranges = []
    for size in sizes:
        ranges.append((0, offset, size))
        offset += size
    return plan_io_tasks(ranges, targets or [[0]] * len(sizes), chunk_size=8192,
                         page_size=4096, staging_limit=staging, device_limit=device,
                         reserved_region_count=2)


def test_full_groups_and_short_remainders():
    assert [t.size for t in plan([1024] * 17)] == [8192, 9216]
    assert [t.size for t in plan([3072] * 6 + [2048, 1024])] == [9216, 12288]
    assert [t.size for t in plan([8192, 16, 8192, 16])] == [8208, 8208]
    assert [t.size for t in plan([16, 8192, 8192])] == [8208, 8192]
    assert [t.size for t in plan([24576, 16])] == [24576, 16]
    assert [t.size for t in plan([32768, 24576, 4096])] == [32768, 28672]


def test_boundaries_and_tight_budgets():
    targets = [[0], [0], [1], [], [0], [0, 1], [0, 1]]
    tasks = plan([16] * len(targets), targets=targets)
    assert [list(t.members()) for t in tasks] == [[0, 1], [2], [3], [4], [5, 6]]
    assert [t.size for t in plan([13, 16, 8, 32])] == [13, 24, 32]
    assert [t.size for t in plan([4096, 4096], staging=8192, offset=16)] == [4096, 4096]
    assert [t.size for t in plan([4096, 4096], device=8208)] == [4096, 4096]
    tasks = plan_io_tasks([(0, 0, 16), (0, 32, 16), (1, 48, 16)], [[0]] * 3,
                          chunk_size=4096, page_size=4096, staging_limit=8192,
                          device_limit=8192, reserved_region_count=2)
    assert len(tasks) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('copy', [False, True])
def test_fused_delivery_and_trace(tmp_path, monkeypatch, copy):
    from safetensors.torch import save_file

    page = os.sysconf('SC_PAGE_SIZE')
    path = tmp_path / 'fused.safetensors'
    values = {f'w{i:02}': torch.full((page,), i, dtype=torch.uint8) for i in range(16)}
    save_file(values, str(path))
    monkeypatch.setenv('INSTANTTENSOR_TRACE_DIR', str(tmp_path))
    # One reserved allocation can serve a task. The next task must wait
    # for the final member, even if the caller releases the first seven.
    with safe_open(str(path), 'pt', 0, copy=copy, backend=Backend.MMAP, chunk_size=8 * page,
                   device_buffer_size=16 * page + 16) as loader:
        received = {}
        for name, value in loader.tensors():
            received[name] = value if copy else value.clone()
        assert loader.loader_handle.storage_reads == 16
    assert all(torch.equal(received[name].cpu(), expected) for name, expected in values.items())
    rows = collect(tmp_path / loader.trace.session)['rows']
    assert len(rows) == 2
    for i, row in enumerate(rows):
        assert row['name'] == f'w{i * 8:02} (fused ×8)'
        assert row['members'] == [[j, f'w{j:02}', page] for j in range(i * 8, i * 8 + 8)]
        assert len(row['reads']) == 1  # Include the unaligned header's extra page.
        assert len(row['gpu']) == 1 and row['gpu'][0]['size'] == 8 * page
        assert sum(e[1] == 'user' for e in row['events']) == 1
