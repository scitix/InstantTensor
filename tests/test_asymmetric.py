"""Real NCCL forwarding, subgroup ranks, repeat-open, drain and failure tests."""
from collections import Counter
from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import pytest
import torch


@pytest.mark.parametrize("mode", ["auto", "two-sided", "one-sided"])
def test_asymmetric_distributed_loading(mode, tmp_path):
    if torch.cuda.device_count() < 3:
        pytest.skip('three GPUs required for a ring wrap and noncontiguous subgroup')
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
        '--nproc_per_node=3', __file__, '--worker', mode], cwd=root,
        env=dict(os.environ, PYTHONPATH=str(root), INSTANTTENSOR_TRACE_DIR=str(tmp_path)),
        capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    if mode == 'one-sided' and "SKIP: host RMA unavailable" in result.stdout:
        pytest.skip("NCCL host RMA unavailable on this communicator")

    from instanttensor.trace._collect import CLAIM_RESPONSE, collect, read_session
    sessions = list(tmp_path.iterdir())
    assert sessions
    if mode == 'two-sided':
        assert 'Using a single communicator' in result.stderr
    for session in sessions:
        ranks = read_session(session)
        sent = Counter((peer, tuple(packet)) for r in ranks for packet, peer, start, end in r['sent'])
        received = Counter((r['rank'], tuple(packet)) for r in ranks for packet, timestamp in r['received'])
        assert sent and sent == received
        assert all(len(packet) == 8 for _, packet in sent)
        assert all(packet[1] == -1 for _, packet in sent if packet[0] == CLAIM_RESPONSE)
        for row in collect(session)['rows']:
            response, = [m for m in row['messages'] if m['kind'] == 'TENSOR_CLAIM_RESPONSE']
            assert response['dst'] == row['owner']
            assert response['route'] <= response['tx'] <= response['rx'] <= response['dispatch'] <= row['assigned']
            for op in row['gpu']:
                if op['kind'] not in ('put', 'send'):
                    continue
                hop = [m for m in row['messages'] if m.get('transfer_src') == op['rank']
                       and m['transfer_dst'] == op['peer']]
                assert len(hop) == (3 if op['kind'] == 'put' else 4)
                assert all('route' in m and 'dispatch' in m for m in hop)
                if op['kind'] == 'send':
                    assert [m['kind'] for m in hop] == [
                        'TRANSFER_REQUEST', 'TRANSFER_MSN_REQUEST', 'TRANSFER_MSN_GRANT', 'TRANSFER_MSN_GRANT']
                    _, _, grant, forwarded = hop
                    assert (grant['sender'], grant['receiver']) == ('msn', op['peer'])
                    assert (forwarded['sender'], forwarded['receiver']) == (op['peer'], op['rank'])
                    assert grant['dispatch'] <= forwarded['route'] <= forwarded['dispatch'] <= op['queued']
                    recv, = [e for e in row['gpu'] if e['kind'] == 'recv' and e['msn'] == op['msn']]
                    assert (recv['rank'], recv['peer']) == (op['peer'], op['rank'])
                    assert recv['comm'] == op['comm'] in (0, 1)


def worker():
    import torch.distributed as dist
    from safetensors.torch import save_file
    from instanttensor import safe_open, Backend, TransferBackend
    transfer_backend = {'one-sided': TransferBackend.NCCL_ONE_SIDED,
                        'two-sided': TransferBackend.NCCL_TWO_SIDED}.get(sys.argv[-1])
    from instanttensor import _C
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
        for scenario in ('overlap', 'exclusive', 'empty-coordinator', 'empty-msn-rank', 'no-split',
                         'early-close', 'all-empty', 'subgroup', 'forced-wrap',
                         'memory-first', 'network-first', 'init-failure', 'failure'):
            if scenario == 'no-split' and transfer_backend != TransferBackend.NCCL_TWO_SIDED:
                continue
            if scenario == 'subgroup':
                group = dist.new_group([0, 2], backend='nccl')
            elif scenario == 'init-failure':
                # Peers can abort this group when the failed rank closes its listener.
                group = dist.new_group(backend='nccl')
            else:
                group = dist.group.WORLD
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
            native_loader = _C.Loader

            def construct_native_loader(*args):
                assert args[3] == [0] * world  # All group members run on this host, including subgroups.
                if scenario in ('memory-first', 'network-first'):
                    # Emulate two nodes with real NCCL transfers. An origin on
                    # rank 0 has both a local and a remote forwarding reference.
                    return native_loader(*args[:3], [0, 0, 1], *args[4:])
                return native_loader(*args)

            loader = None
            try:
                if scenario == 'network-first':
                    os.environ['INSTANTTENSOR_EXP_TRANSFER_POLICY'] = 'NETWORK_FIRST'
                elif scenario == 'memory-first':
                    os.environ['INSTANTTENSOR_EXP_TRANSFER_POLICY'] = 'MEMORY_FIRST'
                else:
                    os.environ.pop('INSTANTTENSOR_EXP_TRANSFER_POLICY', None)
                # A single missing API must disable the collective split on every rank.
                with patch.object(_C, 'has_comm_split_api', return_value=False) if (
                        scenario == 'no-split' and local_rank == 1) else nullcontext():
                    loader = safe_open(path, 'pt', rank, process_group=group, tensor_filter=names,
                        backend=Backend.URING, transfer_backend=transfer_backend, chunk_size=16384, io_depth=3, load_now=False,
                        copy=scenario not in ('early-close', 'forced-wrap'),
                        staging_buffer_size=405504, device_buffer_size=1200016 if scenario == 'network-first' else 800016)
                if scenario == 'no-split':
                    assert not loader.enable_comm_split
                assert loader.transfer_policy.name == ('NETWORK_FIRST' if scenario == 'network-first' else 'MEMORY_FIRST')
                if scenario == 'init-failure':
                    if local_rank == 0:
                        Path(path).write_bytes(b'')
                    dist.barrier(group)
                with patch.object(_C, 'Loader', construct_native_loader), loader:
                    assert loader.transport.listener.fileno() >= 0
                    assert len(loader.transport.endpoints) == world
                    assert loader.transport.backend is group._get_backend(loader.device)
                    assert loader.transport.communicator == loader.transport.backend._comm_ptr()
                    assert loader.loader_handle.num_comm == (2 if loader.enable_comm_split else 1)
                    if scenario == 'forced-wrap':
                        # Split is collective. Hold user releases after open so rank 1
                        # cannot drain the workload before rank 2 claims a reverse hop.
                        while local_rank == 2 and not loader.loader_handle.storage_reads:
                            loader.loader_handle.check_error()
                            time.sleep(0.001)
                        dist.barrier(coordination)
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
                if scenario == 'overlap' and transfer_backend == TransferBackend.NCCL_ONE_SIDED:
                    # A peer can observe FAILED before its own registration returns.
                    # The borrowed NCCL group may already have been aborted.
                    unavailable = torch.tensor(int('host RMA' in str(error)))
                    dist.all_reduce(unavailable, op=dist.ReduceOp.MAX, group=coordination)
                    if unavailable.item():
                        if loader is not None and loader.loader_handle is not None:
                            assert loader.loader_handle.communicator_aborted
                        else:
                            # Preflight rejection leaves the borrowed group usable.
                            marker = torch.tensor(1, device=rank)
                            dist.all_reduce(marker, group=group)
                            assert marker.item() == world
                        print("SKIP: host RMA unavailable")
                        break
                if scenario not in ('failure', 'init-failure'):
                    raise
                if scenario == 'init-failure' and local_rank == 0:
                    assert 'Tensor extends beyond end of file' in str(error), str(error)
                else:
                    assert 'fail' in str(error).lower(), str(error)
                caught = True
            assert loader.transport.listener.fileno() == -1
            if scenario in ('failure', 'init-failure'):
                assert caught
                if scenario == 'init-failure' and local_rank == 0:
                    assert loader.loader_handle is None
                    save_file(data, path)
                else:
                    assert loader.loader_handle.communicator_aborted
            else:
                if scenario in ('all-empty', 'exclusive'):
                    expected_peers = set(range(1, world)) if local_rank == 0 else {0}
                    assert set(loader.loader_handle.connected_peers) == expected_peers
                count = torch.tensor(loader.loader_handle.storage_reads, device=rank)
                dist.all_reduce(count, group=group)
                selected = [None] * world
                dist.all_gather_object(selected, names, group=group)
                assert count.item() == len(set().union(*map(set, selected)))
            if scenario in ('subgroup', 'init-failure'):
                dist.destroy_process_group(group)
            dist.barrier(coordination)
    dist.destroy_process_group()


if __name__ == '__main__':
    worker()
