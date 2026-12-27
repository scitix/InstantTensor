"""Real NCCL forwarding, subgroup ranks, repeat-open, drain and failure tests."""
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest
import torch


@pytest.mark.parametrize("one_sided", [False, True], ids=["two-sided", "one-sided"])
def test_asymmetric_distributed_loading(one_sided, tmp_path):
    if torch.cuda.device_count() < 3:
        pytest.skip('three GPUs required for a ring wrap and noncontiguous subgroup')
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
        '--nproc_per_node=3', __file__, '--worker', *(['--one-sided'] if one_sided else [])], cwd=root,
        env=dict(os.environ, PYTHONPATH=str(root), INSTANTTENSOR_TRACE_DIR=str(tmp_path)),
        capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    if one_sided and "SKIP: host RMA unavailable" in result.stdout:
        pytest.skip("NCCL host RMA unavailable on this communicator")

    from instanttensor.trace._collect import CLAIM_RESPONSE, collect, read_session
    sessions = list(tmp_path.iterdir())
    assert sessions
    for session in sessions:
        ranks = read_session(session)
        sent = Counter((peer, tuple(packet)) for r in ranks for packet, peer, start, end in r['sent'])
        received = Counter((r['rank'], tuple(packet)) for r in ranks for packet, timestamp in r['received'])
        assert sent and sent == received
        assert all(len(packet) == 9 for _, packet in sent)
        assert all(packet[1] == -1 for _, packet in sent if packet[0] == CLAIM_RESPONSE)
        for row in collect(session)['rows']:
            response, = [m for m in row['messages'] if m['kind'] == 'TENSOR_CLAIM_RESPONSE']
            assert response['dst'] == row['owner']
            assert response['route'] <= response['tx'] <= response['rx'] <= response['dispatch'] <= row['assigned']


def worker():
    import torch.distributed as dist
    from safetensors.torch import save_file
    from instanttensor import safe_open, Backend, TransferBackend
    transfer_backend = (TransferBackend.NCCL_ONE_SIDED if '--one-sided' in sys.argv
                        else TransferBackend.NCCL_TWO_SIDED)
    from instanttensor._internal.transport import Transport
    from unittest.mock import patch
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    dist.init_process_group('nccl')
    # Test coordination must not interleave collectives with the loader's
    # native P2P operations on the borrowed NCCL communicator.
    coordination = dist.new_group(backend='gloo')
    data = {f't{i:03}': torch.full((n,), i, dtype=torch.int32)
            for i, n in enumerate([12000, 1, 0, 100000, 39, 20000, 25000, 50000] * 3)}
    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / 'weights.safetensors')
        save_file(data, path)
        # Runtime failure aborts WORLD, so it must be the final scenario.
        for scenario in ('overlap', 'exclusive', 'empty-coordinator', 'empty-msn-rank',
                         'early-close', 'all-empty', 'subgroup', 'forced-wrap', 'init-failure', 'failure'):
            group = dist.new_group([0, 2], backend='nccl') if scenario == 'subgroup' else dist.group.WORLD
            if scenario == 'subgroup' and rank == 1:
                dist.barrier(coordination)
                continue
            local_rank = dist.get_rank(group)
            world = dist.get_world_size(group)
            if scenario == 'overlap':
                names = [name for i, name in enumerate(data) if i % world != local_rank or i % 3 == 0]
            elif scenario == 'exclusive':
                names = [name for i, name in enumerate(data) if i % world == local_rank]
            elif scenario in ('empty-coordinator', 'forced-wrap'):
                names = [] if local_rank == 0 else list(data)
            elif scenario == 'empty-msn-rank':
                names = [] if local_rank == world - 1 else list(data)
            elif scenario == 'all-empty':
                names = []
            else:
                names = list(data)
            caught = False
            original_start = Transport.start

            def start_with_wrap_source(transport, native):
                if scenario != 'forced-wrap':
                    return original_start(transport, native)
                if local_rank != 1:
                    original_start(transport, native)
                # Rank 0 has no demand. Admit rank 2's claim before rank 1 starts
                # its transport, guaranteeing a real b0(rank2) -> b1(rank1) hop.
                while True:
                    claimed = torch.tensor(int(local_rank == 2 and native.storage_reads > 0))
                    dist.all_reduce(claimed, op=dist.ReduceOp.MAX, group=coordination)
                    if claimed.item():
                        break
                if local_rank == 1:
                    original_start(transport, native)

            try:
                loader = safe_open(path, 'pt', rank, process_group=group, tensor_filter=names,
                    backend=Backend.URING, transfer_backend=transfer_backend, chunk_size=16384, io_depth=3, load_now=False,
                    copy=scenario not in ('early-close', 'forced-wrap'),
                    staging_buffer_size=405504, device_buffer_size=800016)
                if scenario == 'init-failure':
                    if local_rank == 0:
                        Path(path).write_bytes(b'')
                    dist.barrier(group)
                with patch.object(Transport, 'start', start_with_wrap_source), loader:
                    assert len(loader.transport.endpoints) == world
                    assert loader.transport.backend is group._get_backend(loader.device)
                    assert loader.transport.communicator == loader.transport.backend._comm_ptr()
                    if scenario == 'failure':
                        dist.barrier(coordination)
                        if local_rank == 0:
                            loader.loader_handle.fail('injected distributed failure')
                    seen = set()
                    for name, tensor in loader.tensors():
                        assert torch.equal(tensor.cpu(), data[name]), name
                        seen.add(name)
                        if loader.copy:
                            tensor.fill_(-1)  # Independent clones must not corrupt forwarding.
                        if scenario == 'early-close' and local_rank == 0:
                            break
                    if scenario != 'early-close' or local_rank != 0:
                        assert seen == set(names)
            except RuntimeError as error:
                if scenario == 'overlap' and transfer_backend == TransferBackend.NCCL_ONE_SIDED and 'host RMA' in str(error):
                    # An unavailable window must fail before the borrowed group is aborted.
                    marker = torch.tensor(1, device=rank)
                    dist.all_reduce(marker, group=group)
                    assert marker.item() == world
                    print("SKIP: host RMA unavailable")
                    break
                if scenario not in ('failure', 'init-failure'):
                    raise
                assert 'fail' in str(error).lower(), str(error)
                caught = True
            if scenario in ('failure', 'init-failure'):
                assert caught
                if scenario == 'failure':
                    assert loader.transport.aborted
                else:
                    # Failure before transport startup leaves the parent usable.
                    marker = torch.tensor(1, device=rank)
                    dist.all_reduce(marker, group=group)
                    assert marker.item() == world
                    save_file(data, path)
            else:
                if scenario in ('all-empty', 'exclusive'):
                    expected_peers = set(range(1, world)) if local_rank == 0 else {0}
                    assert set(loader.transport.connected_peers) == expected_peers
                count = torch.tensor(loader.loader_handle.storage_reads, device=rank)
                dist.all_reduce(count, group=group)
                selected = [None] * world
                dist.all_gather_object(selected, names, group=group)
                assert count.item() == len(set().union(*map(set, selected)))
            if scenario == 'subgroup':
                dist.destroy_process_group(group)
            dist.barrier(coordination)
    dist.destroy_process_group()


if __name__ == '__main__':
    worker()
