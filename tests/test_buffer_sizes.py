from contextlib import nullcontext

import pytest
from instanttensor._C import FusedTensor
from instanttensor._internal import constants
from instanttensor._internal.buffers import resolve_buffer_sizes


def resolve(sizes, **kwargs):
    options = dict(rank=0, world_size=1, page_size=4096, chunk_size=4096, io_depth=2, max_local_world_size=1, reserved_device_buffer_count=2,
                   staging_budget=1 << 30, device_budget=1 << 30,
                   staging_size=None, device_size=None)
    options.update(kwargs)
    return resolve_buffer_sizes([FusedTensor(0, 4096, n, [0], i, 1) for i, n in enumerate(sizes)], **options)


def test_default_uses_byte_weighted_quantile():
    # 18 tensors of 2 pages are 83.7% of bytes; Q is 3 pages, not 2.
    result = resolve([8192]*18 + [12288,16384])
    assert result.staging == 24576
    assert result.aligned_max_fused_tensor_size == 16384
    assert result.device == 32768 + (512 << 20)


def test_byte_quantile_rounds_down_to_whole_bytes():
    # 90% of 40961 is 36864.9. The first nine tensors cover 36864 bytes.
    assert resolve([4096] * 9 + [4097]).staging == 8192


def test_default_staging_scales_with_larger_of_quantile_and_chunk_size():
    assert resolve([256 << 10] * 4096, chunk_size=2 << 20, io_depth=32).staging == 64 << 20
    assert resolve([256 << 10] * 4096, chunk_size=8 << 20, io_depth=32).staging == 256 << 20
    assert resolve([4 << 20] * 16, chunk_size=2 << 20, io_depth=4).staging == 16 << 20
    assert resolve([4097] * 12, io_depth=2).staging == 3 * 4096


@pytest.mark.parametrize('ranks', [1, 3, 8])
def test_default_staging_cap_is_shared_and_page_aligned(ranks):
    result = resolve([1 << 30] * 160, io_depth=64, max_local_world_size=ranks,
                     staging_budget=64 << 30, device_budget=4 << 30)
    assert result.staging == (40 << 30) // ranks // 4096 * 4096


def test_staging_load_cap_rounds_down_and_respects_the_minimum():
    assert resolve([4096] * 11, io_depth=16).staging == 2 * 4096
    assert resolve([4097], io_depth=16).staging == 2 * 4096
    assert resolve([4096] * 11, io_depth=16, staging_size=65536).staging == 65536


def test_staging_load_cap_uses_rank_preassignment():
    # Rank 0 owns four pages, rank 1 owns twelve, and rank 2 has no demand.
    tensors = [FusedTensor(0, i * 4096, 4096, [0] if i < 4 else [1], i, 1) for i in range(16)]
    sizes = [resolve_buffer_sizes(tensors, rank=rank, world_size=3, page_size=4096, chunk_size=4096,
                max_local_world_size=3, io_depth=16, reserved_device_buffer_count=2, staging_budget=1 << 30,
                device_budget=1 << 30, staging_size=None, device_size=None).staging for rank in range(3)]
    assert sizes == [4096, 3 * 4096, 4096]


def test_staging_minimum_can_exceed_the_default_cap_but_not_the_budget():
    options = dict(max_local_world_size=8, staging_budget=8 << 30, device_budget=16 << 30)
    assert resolve([6 << 30], **options).staging == 6 << 30
    assert resolve([6 << 30], staging_size=7 << 30, **options).staging == 7 << 30
    options['staging_budget'] = (6 << 30) - 1
    with pytest.raises(ValueError, match='staging_buffer_size must be at least'):
        resolve([6 << 30], **options)


def test_staging_capped_by_budget_without_changing_io_depth():
    assert resolve([16384], staging_budget=20000).staging == 16384
    with pytest.raises(ValueError, match='staging_buffer_size'):
        resolve([16384], staging_budget=16383)


def test_padding_and_dtype_alignment_are_part_of_minimum():
    with pytest.raises(ValueError, match='staging_buffer_size'):
        resolve_buffer_sizes([FusedTensor(0, 4095, 4097, [0], 0, 1)], rank=0, world_size=1, page_size=4096, chunk_size=4096, max_local_world_size=1,
            io_depth=1, staging_budget=1<<20, device_budget=1<<20, reserved_device_buffer_count=2,
            staging_size=4096, device_size=None)
    assert resolve([17], device_size=80).aligned_max_fused_tensor_size == 32
    with pytest.raises(ValueError, match='2 reserved regions'):
        resolve([17], device_size=64)


def test_network_first_reserves_a_third_aligned_region():
    assert resolve([17], reserved_device_buffer_count=3).device == 96 + (512 << 20)
    assert resolve([17], reserved_device_buffer_count=3, device_budget=112).device == 112
    with pytest.raises(ValueError, match='3 reserved regions'):
        resolve([17], reserved_device_buffer_count=3, device_size=96)


def test_explicit_sizes_are_preserved():
    result=resolve([16], staging_size=8192, device_size=96)
    assert (result.staging,result.device)==(8192,96)
    with pytest.raises(ValueError, match='resource budget'):
        resolve([16], device_size=(1<<30)+1)


def test_empty_union_and_zero_tensors():
    for sizes in ([],[0,0]):
        result=resolve(sizes)
        assert result.staging == 4096
        assert result.aligned_max_fused_tensor_size == constants.MAX_TENSOR_ALIGNMENT
        assert result.device == 3 * constants.MAX_TENSOR_ALIGNMENT
        for field in ("device_size", "staging_size", "device_budget", "staging_budget"):
            with pytest.raises(ValueError):
                resolve(sizes, **{field: 0})


@pytest.mark.parametrize("sizes, staging", [([], 4096), ([0, 0], 4096), ([0, 1], 4096)])
def test_budget_must_fit_both_aligned_regions_and_shared_capacity(sizes, staging):
    minimum = 3 * constants.MAX_TENSOR_ALIGNMENT
    result = resolve(sizes, staging_budget=staging, device_budget=minimum)
    assert result.staging == staging
    assert result.device == minimum
    with pytest.raises(ValueError, match="device_buffer_size"):
        resolve(sizes, staging_budget=staging, device_budget=minimum - 1)


def test_union_does_not_count_filtered_or_duplicate_requests():
    options=dict(rank=0,world_size=2,page_size=4096,chunk_size=4096,max_local_world_size=1,io_depth=1,reserved_device_buffer_count=2,staging_budget=1<<30,
                 device_budget=1<<30,staging_size=None,device_size=None)
    a=resolve_buffer_sizes([FusedTensor(0, 4096, 4096, [0, 1], 0, 1), FusedTensor(0, 8192, 1<<29, [], 1, 1)],**options)
    b=resolve([4096],io_depth=1)
    assert a==b


@pytest.mark.parametrize("options", [{"staging_size": 8193}, {"device_size": 97}])
def test_unaligned_explicit_pool_capacity_is_rejected(options):
    with pytest.raises(ValueError, match="multiple"):
        resolve([16], **options)


def test_default_device_capacity_floors_the_budget():
    assert resolve([1], device_budget=100).device == 96


def prepared_loader(monkeypatch, filename='unused', **kwargs):
    from instanttensor._internal import loader as impl
    from instanttensor._internal.resources import ResourceBudget
    monkeypatch.setattr(impl.torch.cuda, 'device', lambda _: nullcontext())
    monkeypatch.setattr(impl, 'file_in_memory', lambda _: False)
    monkeypatch.setattr(impl, 'negotiate_resources', lambda *a, **k: ResourceBudget(8, 1<<30, 1<<30, 1))
    monkeypatch.setattr(impl, 'read_safetensors_metadata', lambda _: (None,
        {'w': {'dtype': 'I8', 'shape': [16], 'data_offsets': [0,16]}}, 128))
    return impl.safe_open(filename, 'pt', 'cuda:0', backend=impl.Backend.MMAP,
                          load_now=False, **kwargs)


def test_transfer_policy_environment_controls_reserved_capacity(monkeypatch):
    monkeypatch.delenv('INSTANTTENSOR_EXP_TRANSFER_POLICY', raising=False)
    assert prepared_loader(monkeypatch, device_buffer_size=48).device_buffer_size == 48
    monkeypatch.setenv('INSTANTTENSOR_EXP_TRANSFER_POLICY', 'NETWORK_FIRST')
    with pytest.raises(ValueError, match='3 reserved regions'):
        prepared_loader(monkeypatch, device_buffer_size=48)
    assert prepared_loader(monkeypatch, device_buffer_size=64).device_buffer_size == 64
    monkeypatch.setenv('INSTANTTENSOR_EXP_TRANSFER_POLICY', 'invalid')
    with pytest.raises(ValueError, match='INSTANTTENSOR_EXP_TRANSFER_POLICY'):
        prepared_loader(monkeypatch)


def test_legacy_buffer_alias_and_precedence(monkeypatch):
    monkeypatch.setenv('INSTANTTENSOR_DEVICE_BUFFER_SIZE', '128')
    monkeypatch.setenv('INSTANTTENSOR_BUFFER_SIZE', '64')
    loader = prepared_loader(monkeypatch, device_buffer_size=96)
    assert loader.device_buffer_size == 96
    with pytest.warns(DeprecationWarning):
        loader = prepared_loader(monkeypatch, buffer_size=80)
    assert loader.device_buffer_size == 80
    assert prepared_loader(monkeypatch).device_buffer_size == 128
    monkeypatch.delenv('INSTANTTENSOR_DEVICE_BUFFER_SIZE')
    with pytest.warns(DeprecationWarning):
        assert prepared_loader(monkeypatch).device_buffer_size == 64
    with pytest.raises(ValueError, match='not both'):
        prepared_loader(monkeypatch, buffer_size=64, device_buffer_size=96)


def test_device_staging_uses_half_budget(monkeypatch):
    from instanttensor._internal import loader as impl
    monkeypatch.setattr(impl, 'negotiate_backend', lambda *a: impl.Backend.CUFILE)
    loader = prepared_loader(monkeypatch)
    assert loader.device_buffer_size <= 1 << 29
    assert loader.staging_buffer_size <= 1 << 29
    with pytest.raises(ValueError, match='resource budget'):
        prepared_loader(monkeypatch, staging_buffer_size=(1<<29)+1)
    with pytest.raises(ValueError, match='resource budget'):
        prepared_loader(monkeypatch, device_buffer_size=(1<<29)+1)


def test_staging_environment_and_explicit_precedence(monkeypatch):
    monkeypatch.setenv('INSTANTTENSOR_STAGING_BUFFER_SIZE', '16384')
    assert prepared_loader(monkeypatch).staging_buffer_size == 16384
    assert prepared_loader(monkeypatch, staging_buffer_size=8192).staging_buffer_size == 8192


def test_empty_files_do_not_create_tensor_ranges(monkeypatch):
    from instanttensor._internal import loader as impl
    metadata = {'w': {'dtype': 'I8', 'shape': [16], 'data_offsets': [0, 16]}}
    monkeypatch.setattr(impl.safe_open, '_read_metadata', lambda _: [
        (None, {}, 128), (None, metadata, 256), (None, {}, 512)])
    loader = prepared_loader(monkeypatch, filename=['a', 'b', 'c'])
    assert loader.keys() == loader.offset_keys() == ['w']
    assert loader.tensor_ranges == [(1, 256, 16)]
    assert loader.tensor_target_ranks == [[0]]
