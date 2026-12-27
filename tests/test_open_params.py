from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

import torch
import torch.distributed as dist

import instanttensor._internal.loader as impl


def make_loader(process_group, device):
    loader = impl.safe_open.__new__(impl.safe_open)
    loader.process_group = process_group
    loader.rank = dist.get_rank(process_group) if process_group is not None else 0
    loader.world_size = dist.get_world_size(process_group) if process_group is not None else 1
    loader.device = device
    loader.device_idx = device.index
    loader.filename = ['unused.safetensors']
    loader._invalidated = False
    loader.loader_handle = None
    loader.staging_buffer_size = 1 << 26
    loader.device_buffer_size = 1 << 26
    loader.aligned_maximum_tensor_size = 0
    loader.tensor_target_ranks = []
    loader.transport = None
    loader.buffer_size = 1 << 26
    loader.chunk_size = 1 << 23
    loader.io_depth = 2
    loader.backend = impl.Backend.URING
    loader.transfer_backend = impl.TransferBackend.NCCL_TWO_SIDED
    loader.tensor_ranges = [(0, 128, 1 << 32), (1, 128, 128)]
    loader.tensor_keep = [True, False]
    return loader


class OpenParamsTest(unittest.TestCase):
    def test_local_open_skips_collective(self):
        loader = make_loader(None, torch.device('cpu'))
        with mock.patch.object(dist, 'all_gather_into_tensor') as gather, \
             mock.patch.object(torch.cuda, 'device'), \
             mock.patch.object(impl._C, 'Loader') as native_open:
            loader._check_open_params()
            loader._open()
        gather.assert_not_called()
        native_open.assert_called_once()
        self.assertIs(loader.loader_handle, native_open.return_value)
        with mock.patch.object(torch.cuda, "device"), mock.patch.object(torch.cuda, "current_stream"):
            loader._close()

    def test_final_check_precedes_native_construction(self):
        metadata = {'weight': {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]}}

        def check(loader):
            self.assertEqual(loader.transfer_backend, impl.TransferBackend.NCCL_TWO_SIDED)
            self.assertEqual(loader.tensor_target_ranks, [[0]])
            self.assertGreater(loader.staging_buffer_size, 0)
            self.assertGreater(loader.device_buffer_size, 0)
            self.assertEqual(loader.aligned_maximum_tensor_size, 16)
            raise ValueError('mismatch')

        for load_now in (False, True):
            with self.subTest(load_now=load_now), \
                 mock.patch.object(torch.cuda, 'device'), \
                 mock.patch.object(impl, 'file_in_memory', return_value=False), \
                 mock.patch.object(impl, 'negotiate_resources', return_value=mock.Mock(
                     avail_mem=1 << 30, avail_device_mem=1 << 30, avail_cpus=4, max_local_world_size=1)), \
                 mock.patch.object(impl.safe_open, '_read_metadata', return_value=[(None, metadata, 128)]), \
                 mock.patch.object(impl.safe_open, '_check_open_params', autospec=True, side_effect=check) as final_check, \
                 mock.patch.object(impl._C, 'Loader') as native_open:
                with self.assertRaisesRegex(ValueError, 'mismatch'):
                    loader = impl.safe_open('unused.safetensors', 'pt', 'cuda:0',
                                            backend=impl.Backend.MMAP, load_now=load_now)
                    final_check.assert_not_called()
                    with loader:
                        self.fail('unexpected native open')
                final_check.assert_called_once()
                native_open.assert_not_called()

    def test_distributed_cpu_validation(self):
        self.run_distributed('gloo')

    @unittest.skipUnless(torch.cuda.device_count() >= 2, 'two GPUs required')
    def test_distributed_cuda_validation(self):
        self.run_distributed('nccl')

    def run_distributed(self, backend):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([
            sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
            __file__, '--distributed', backend,
        ], cwd=root, env=dict(os.environ, PYTHONPATH=str(root)),
            capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def exercise_distributed(backend):
    rank = int(os.environ['LOCAL_RANK'])
    device = torch.device('cuda', rank) if backend == 'nccl' else torch.device('cpu')
    if backend == 'nccl':
        torch.cuda.set_device(device)
    dist.init_process_group(backend, timeout=timedelta(seconds=20))
    try:
        loader = make_loader(dist.group.WORLD, device)
        loader.tensor_keep = [rank == 0, rank != 0]
        loader._check_open_params()
        loader.tensor_ranges, loader.tensor_keep = [], []
        loader._check_open_params()

        loader.tensor_keep = [True] * rank
        try:
            loader._negotiate_tensor_selection()
        except ValueError as error:
            assert 'tensor_count' in str(error)
        else:
            raise AssertionError(f'Rank {rank} missed a mismatched tensor count')

        changes = [
            ('device_buffer_size', 1 << 27), ('aligned_maximum_tensor_size', 32), ('chunk_size', 1 << 22),
            ('transfer_backend', impl.TransferBackend.NCCL_ONE_SIDED),
            ('io_depth', 3), ('backend', impl.Backend.AIO),
            # Only the upper 32 bits differ, so truncating ranges would miss this.
            ('tensor_ranges', [(0, 128, 0), (1, 128, 128)]),
            ('tensor_ranges', [(0, 128, 1 << 32)]),
            ('staging_buffer_size', 1 << 27),
            ('page_size', os.sysconf('SC_PAGE_SIZE') * 2),
        ]
        for field, value in changes:
            loader = make_loader(dist.group.WORLD, device)
            page_size = os.sysconf('SC_PAGE_SIZE')
            if rank == 1:
                if field == 'page_size':
                    page_size = value
                else:
                    setattr(loader, field, value)
            with mock.patch.object(impl.os, 'sysconf', return_value=page_size), \
                 mock.patch.object(impl._C, 'Loader') as native_open:
                try:
                    loader._check_open_params()
                except ValueError as error:
                    assert str(error) == 'Loader open parameters differ across ranks: ' + field, error
                else:
                    raise AssertionError(f'Rank {rank} did not reject {field}')
                native_open.assert_not_called()
                assert loader.loader_handle is None

        # A single-rank subgroup must skip the check even when its global rank is 1.
        subgroup = dist.new_group([1], backend=backend)
        if rank == 1:
            loader = make_loader(subgroup, device)
            with mock.patch.object(dist, 'all_gather_into_tensor') as gather:
                loader._check_open_params()
            gather.assert_not_called()
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    if '--distributed' in sys.argv:
        exercise_distributed(sys.argv[-1])
    else:
        unittest.main()
