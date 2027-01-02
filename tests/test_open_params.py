from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys
import tempfile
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
    loader.copy = False
    loader.requested_staging_buffer_size = None
    loader.staging_buffer_size = 1 << 26
    loader.device_buffer_size = 1 << 26
    loader.aligned_max_fused_tensor_size = 0
    loader.tensor_target_ranks = []
    loader.fused_tensors = []
    loader.transport = None
    loader.buffer_size = 1 << 26
    loader.chunk_size = 1 << 23
    loader.io_depth = 2
    loader.backend = impl.Backend.URING
    loader.transfer_backend = impl.TransferBackend.NCCL_TWO_SIDED
    loader.transfer_policy = impl.TransferPolicy.MEMORY_FIRST
    loader.tensor_ranges = [(0, 128, 1 << 32), (1, 128, 128)]
    loader.tensor_keep = [True, False]
    return loader


class OpenParamsTest(unittest.TestCase):
    def test_transfer_backend_selection(self):
        one, two = impl.TransferBackend.NCCL_ONE_SIDED, impl.TransferBackend.NCCL_TWO_SIDED

        def select(requested, local_reason, remote_status, remote_split=True):
            loader = make_loader(None, torch.device('cpu'))
            loader.world_size = 2
            loader.process_group = mock.Mock()
            loader.transfer_backend = requested

            def gather(statuses, local_status, group):
                self.assertEqual(local_status[0].item(), requested.value if requested else 0)
                remote = statuses.view(2, -1)[1]
                remote.copy_(local_status)
                remote[1] = remote_status
                remote[3] = remote_split

            with mock.patch.object(impl._C, 'has_comm_split_api', return_value=True), \
                 mock.patch.object(impl._C, 'nccl_one_sided_unavailable_reason', side_effect=[local_reason]) as query, \
                 mock.patch.object(dist, 'all_gather_into_tensor', side_effect=gather) as exchange:
                loader._negotiate_transfer_backend()
                exchange.assert_called_once()
                self.assertEqual(loader.enable_comm_split, loader.transfer_backend == two and remote_split)
                if requested == two:
                    query.assert_not_called()
                else:
                    query.assert_called_once()
            return loader.transfer_backend

        self.assertIs(select(None, '', 1), one)
        with mock.patch.object(impl, '_emitted_backend_warnings', set()):
            with self.assertWarnsRegex(RuntimeWarning, 'one-sided.*performance'):
                self.assertIs(select(None, '', 0), two)
            self.assertIs(select(None, 'old NCCL', 1), two)
        self.assertIs(select(two, '', 1), two)
        self.assertIs(select(two, '', 1, remote_split=False), two)
        self.assertIs(select(one, '', 1), one)
        with self.assertRaisesRegex(RuntimeError, 'another rank'):
            select(one, '', 0)
        with self.assertRaisesRegex(RuntimeError, 'old NCCL'):
            select(one, 'old NCCL', 1)
        with self.assertRaisesRegex(RuntimeError, 'properties on rank 1'):
            select(None, '', -1)
        with self.assertRaisesRegex(RuntimeError, 'properties on rank 0'):
            select(None, RuntimeError('query failed'), 1)

    def test_local_open_skips_collective(self):
        loader = make_loader(None, torch.device('cpu'))
        loader.transfer_backend = None
        with mock.patch.object(dist, 'all_gather_into_tensor') as gather, \
             mock.patch.object(torch.cuda, 'device'), \
             mock.patch.object(impl._C, 'Loader') as native_open:
            loader._check_open_params()
            loader._negotiate_transfer_backend()
            loader._open()
        gather.assert_not_called()
        self.assertIs(loader.transfer_backend, impl.TransferBackend.NCCL_TWO_SIDED)
        native_open.assert_called_once()
        self.assertEqual(native_open.call_args.args[3], [0])
        native_open.return_value.start.assert_not_called()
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
            self.assertEqual(loader.aligned_max_fused_tensor_size, 16)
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
        loader.staging_buffer_size += rank * 4096
        loader.tensor_keep = [rank == 0, rank != 0]
        loader._check_open_params()
        loader.tensor_ranges, loader.tensor_keep = [], []
        loader._check_open_params()

        loader.transfer_backend = None if rank == 0 else impl.TransferBackend.NCCL_TWO_SIDED
        loader.tensor_keep = [True] * rank
        for field, negotiate in [('transfer_backend', loader._negotiate_transfer_backend),
                                 ('tensor_count', loader._negotiate_tensor_selection)]:
            try:
                negotiate()
            except ValueError as error:
                assert field in str(error)
            else:
                raise AssertionError(f'Rank {rank} missed a mismatched {field} during negotiation')

        loader.transfer_backend = impl.TransferBackend.NCCL_TWO_SIDED
        for peer_policy, reason in [('NETWORK_FIRST', 'differs across ranks'), ('invalid', 'invalid on rank 1')]:
            policy = peer_policy if rank == 1 else 'MEMORY_FIRST'
            with mock.patch.dict(os.environ, INSTANTTENSOR_EXP_TRANSFER_POLICY=policy):
                try:
                    loader._negotiate_transfer_backend()
                except ValueError as error:
                    assert 'INSTANTTENSOR_EXP_TRANSFER_POLICY' in str(error) and reason in str(error)
                else:
                    raise AssertionError(f'unexpected transfer policy accepted: {peer_policy}')

        changes = [
            ('device_buffer_size', 1 << 27), ('aligned_max_fused_tensor_size', 32), ('chunk_size', 1 << 22),
            ('transfer_backend', impl.TransferBackend.NCCL_ONE_SIDED),
            ('transfer_policy', impl.TransferPolicy.NETWORK_FIRST),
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
                elif field == 'staging_buffer_size':
                    loader.requested_staging_buffer_size = value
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

        if backend == 'nccl':
            from safetensors.torch import save_file

            # The coordinator has no demand. Rank 1 must still be able to claim
            # more bytes than the coordinator's entire staging pool.
            page = os.sysconf('SC_PAGE_SIZE')
            weights = {f'w{i}': torch.full((page,), i, dtype=torch.uint8) for i in range(16)}
            with tempfile.TemporaryDirectory() as directory:
                path = str(Path(directory) / 'weights.safetensors')
                save_file(weights, path)
                with impl.safe_open(path, 'pt', device, process_group=dist.group.WORLD,
                                    backend=impl.Backend.MMAP, chunk_size=page, io_depth=8,
                                    tensor_filter=list(weights) if rank else []) as loader:
                    assert loader.staging_buffer_size == (4 if rank else 2) * page
                    seen = set()
                    for name, tensor in loader.tensors():
                        assert torch.equal(tensor.cpu(), weights[name])
                        seen.add(name)
                    assert seen == (set(weights) if rank else set())

        # A single-rank subgroup must skip the check even when its global rank is 1.
        subgroup = dist.new_group([1], backend=backend)
        if rank == 1:
            loader = make_loader(subgroup, device)
            with mock.patch.object(dist, 'all_gather_into_tensor') as gather:
                loader._check_open_params()
                loader._negotiate_transfer_backend()
            gather.assert_not_called()
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    if '--distributed' in sys.argv:
        exercise_distributed(sys.argv[-1])
    else:
        unittest.main()
