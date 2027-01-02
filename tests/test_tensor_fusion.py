import os

import pytest
import torch

from instanttensor import Backend, safe_open
from instanttensor._internal.tensor_fusion import fuse_tensor_io
from instanttensor.trace._collect import collect


def plan(sizes, *, widths=None, targets=None, staging=1 << 30, device=1 << 30, offset=0):
    ranges = []
    for size in sizes:
        ranges.append((0, offset, size))
        offset += size
    return fuse_tensor_io(ranges, targets or [[0]] * len(sizes), widths or [1] * len(sizes),
                          chunk_size=8192, page_size=4096, staging_limit=staging,
                          device_limit=device, reserved_device_buffer_count=2)


def test_full_groups_and_short_remainders():
    target = 8192
    assert [t.size for t in plan([target, target])] == [target, target]
    assert [t.size for t in plan([1024] * 16)] == [target, target]
    assert [t.size for t in plan([1024] * 17)] == [target, target + 1024]
    assert [t.size for t in plan([3072] * 6 + [2048, 1024])] == [9216, 12288]
    assert [t.size for t in plan([target, 16, target, 16])] == [target + 16, target + 16]
    assert [t.size for t in plan([16, target, target])] == [target + 16, target]
    # A large tensor can absorb nearly one chunk on each side.
    sizes = [target - 1, 4 * target, target - 1]
    assert [t.size for t in plan(sizes)] == [sum(sizes)]


def test_boundaries_and_tight_budgets():
    targets = [[0], [0], [1], [], [0], [0, 1], [0, 1]]
    fused = plan([16] * len(targets), targets=targets)
    assert [(t.first_tensor_id, t.tensor_count) for t in fused] == [(0, 2), (2, 1), (3, 1), (4, 1), (5, 2)]
    assert [t.size for t in plan([13, 16, 8, 32], widths=[1, 4, 8, 16])] == [13, 24, 32]
    assert [t.size for t in plan([4096, 4096], staging=8192, offset=16)] == [4096, 4096]
    assert [t.size for t in plan([4096, 4096], device=8208)] == [4096, 4096]
    fused = fuse_tensor_io([(0, 0, 16), (0, 32, 16), (1, 48, 16)], [[0]] * 3, [1] * 3,
                           chunk_size=4096, page_size=4096, staging_limit=8192,
                           device_limit=8192, reserved_device_buffer_count=2)
    assert len(fused) == 3


def test_member_alignment_survives_group_fusion():
    assert [t.size for t in plan([1, 3, 4, 8], widths=[1, 1, 4, 8])] == [16]
    # The short group after the large tensor starts with bytes but also
    # contains a float64. Moving it by four bytes would misalign that member.
    assert [t.size for t in plan([65540, 8, 8], widths=[4, 1, 8])] == [65540, 16]
    assert [t.size for t in plan([65544, 8, 8], widths=[4, 1, 8])] == [65560]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_mixed_dtype_device_alignment(tmp_path):
    from safetensors.torch import save_file

    path = tmp_path / 'mixed.safetensors'
    values = {name: torch.tensor([i], dtype=dtype) for i, (name, dtype) in enumerate(
        [('a', torch.float64), ('b', torch.float32), ('c', torch.float16), ('d', torch.uint8)])}
    save_file(values, str(path))
    with safe_open(str(path), 'pt', 0, copy=False, backend=Backend.MMAP) as loader:
        assert len(loader.fused_tensors) == 1
        addresses = []
        for name, tensor in loader.tensors():
            addresses.append(tensor.data_ptr())
            assert tensor.data_ptr() % tensor.element_size() == 0
            torch.testing.assert_close(tensor.cpu(), values[name])
    assert addresses[0] % 16 == 0
    assert [ptr - addresses[0] for ptr in addresses] == [0, 8, 12, 14]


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
