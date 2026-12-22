"""Metadata partitioning and collective error propagation on a CPU process group."""
from contextlib import nullcontext
from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from instanttensor._internal import loader as impl


def metadata_loader(rank, world_size, filenames, distributed):
    loader = impl.safe_open.__new__(impl.safe_open)
    loader.rank = rank
    loader.world_size = world_size
    loader.filename = filenames
    loader.process_group = dist.group.WORLD if world_size > 1 else None
    loader.device = torch.device('cpu')
    loader.distributed_metadata_read = distributed
    return loader


@pytest.mark.parametrize('distributed', [False, True])
def test_single_rank_metadata_read(distributed):
    for filenames in ([], ['a', 'b']):
        loader = metadata_loader(0, 1, filenames, distributed)
        with patch.object(impl, 'read_safetensors_metadata', side_effect=lambda path: path) as read, \
             patch.object(dist, 'all_reduce') as reduce, \
             patch.object(dist, 'all_gather_object') as gather:
            assert loader._read_metadata() == filenames
        assert sorted(call.args[0] for call in read.call_args_list) == filenames
        reduce.assert_not_called()
        gather.assert_not_called()


def test_distributed_metadata_read():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
        '--nproc-per-node=2', __file__], cwd=root, env=dict(os.environ, PYTHONPATH=str(root)),
        capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


def worker():
    dist.init_process_group('gloo', timeout=timedelta(seconds=20))
    rank = dist.get_rank()
    try:
        # The production loader uses CUDA/NCCL; this tests its metadata protocol
        # on CPU/Gloo, without the NCCL current-device context.
        with patch.object(torch.cuda, 'device', return_value=nullcontext()):
            for distributed in (False, True):
                for filenames in ([], ['a'], ['a', 'b', 'c', 'd', 'e']):
                    loader = metadata_loader(rank, 2, filenames, distributed)
                    with patch.object(impl, 'read_safetensors_metadata', side_effect=lambda path: path) as read:
                        assert loader._read_metadata() == filenames
                    if distributed:
                        count, remainder = divmod(len(filenames), 2)
                        start = count * rank + min(rank, remainder)
                        expected = filenames[start:start + count + (rank < remainder)]
                    else:
                        expected = filenames
                    assert sorted(call.args[0] for call in read.call_args_list) == expected

                loader = metadata_loader(rank, 2, ['a', 'b'], distributed)
                def read(path):
                    if rank == 0:
                        raise OSError('injected metadata failure')
                    return path
                with patch.object(impl, 'read_safetensors_metadata', side_effect=read), \
                     patch.object(dist, 'all_gather_object') as gather, \
                     pytest.raises(RuntimeError, match='could not be read on every rank'):
                    loader._read_metadata()
                gather.assert_not_called()

            loader = metadata_loader(rank, 2, [], rank == 0)
            with patch.object(dist, 'all_gather_object') as gather, \
                 pytest.raises(ValueError, match='distributed_metadata_read must be identical'):
                loader._read_metadata()
            gather.assert_not_called()
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    worker()
