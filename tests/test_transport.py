from ipaddress import ip_address
from pathlib import Path
import socket
import subprocess
from unittest.mock import Mock

import pytest
import torch

from instanttensor._internal import transport


@pytest.mark.parametrize('pattern,family,expected', [
    ('', '', ['10.1.1.1', '10.0.0.1', '10.0.0.2', 'fd00::1', '172.17.0.1', '127.0.0.1', '192.168.1.1']),
    ('eth', 'AF_INET', ['10.0.0.1', '10.0.0.2']),
    ('=eth0', 'AF_INET6', ['fd00::1']),
    ('^=lo,docker0,virbr0,ib0', 'AF_INET', ['10.0.0.1', '10.0.0.2']),
    ('=eth', '', []),
])
def test_tcp_candidates(monkeypatch, pattern, family, expected):
    monkeypatch.setenv('NCCL_SOCKET_IFNAME', pattern)
    monkeypatch.setenv('NCCL_SOCKET_FAMILY', family)
    interfaces = [
        ('lo', '127.0.0.1'), ('docker0', '172.17.0.1'), ('virbr0', '192.168.1.1'),
        ('eth0', '10.0.0.1'), ('eth0', '10.0.0.2'), ('eth0', 'fd00::1'),
        ('eth0', 'fe80::1%eth0'), ('ib0', '10.1.1.1')]
    monkeypatch.setattr(transport, 'network_interfaces', lambda: interfaces)
    assert list(map(str, transport.local_addresses())) == expected


def test_network_interfaces(monkeypatch):
    monkeypatch.setattr(transport.psutil, 'net_if_stats', lambda: {
        'up': Mock(isup=True), 'down': Mock(isup=False)})
    monkeypatch.setattr(transport.psutil, 'net_if_addrs', lambda: {
        'up': [Mock(family=socket.AF_INET, address='10.0.0.1'),
               Mock(family=socket.AF_INET6, address='fd00::1'),
               Mock(family=socket.AF_PACKET)],
        'down': [Mock(family=socket.AF_INET)],
        'new': [Mock(family=socket.AF_INET)]})
    assert transport.network_interfaces() == [
        ('up', '10.0.0.1'), ('up', 'fd00::1')]


def test_address_exchange_preserves_candidates_and_rank_zero_magic(monkeypatch):
    random_bytes = Mock(return_value=b'\x80' + bytes(7))
    monkeypatch.setattr(transport.os, 'urandom', random_bytes)
    monkeypatch.setattr(transport, 'get_host_boot_id', lambda: '0' * 32)
    monkeypatch.setattr(transport.socket, 'socket', Mock(side_effect=AssertionError))
    candidates = [
        list(map(ip_address, ['fd00::1', 'fd00::4', '10.0.0.1'])),
        list(map(ip_address, ['10.0.0.2', 'fd00::2'])),
    ]
    rows = []

    def gather(record, group, device):
        rows.append(record)
        return rows

    negotiate = Mock(return_value=[ip_address('fd00::1'), ip_address('fd00::2')])
    monkeypatch.setattr(transport, 'exchange_routes', negotiate)
    monkeypatch.setattr(transport, 'gather_records', gather)
    for rank, values in enumerate(candidates):
        monkeypatch.setattr(transport, 'local_addresses', Mock(return_value=values))
        transport.exchange_addresses(None, None, rank)
    random_bytes.assert_called_once_with(8)
    assert [row[0] for row in rows] == [-(1 << 63), 0]
    assert [len(row) for row in rows] == [4 + 3 * len(group) for group in candidates]
    rows[1].extend([0] * 3)
    monkeypatch.setattr(transport, 'gather_records', lambda *args: rows)
    magic, chosen, node_id_by_rank = transport.exchange_addresses(None, None, 1)
    assert node_id_by_rank == [0, 0]
    negotiate.assert_called_with(None, None, 1, node_id_by_rank, candidates)
    assert magic == -(1 << 63)
    assert chosen == negotiate.return_value


@pytest.mark.parametrize('pattern,peer_ips,same_host,error', [
    ('bond1', ['10.0.2.1'], False, None),
    ('=bond1', ['10.0.1.1'], True, None),
    ('bond1', ['10.0.1.1'], False, 'same TCP address'),
    ('bond1', ['fd00::1'], False, 'same IP family'),
    ('', ['10.0.2.1'], False, None),
    ('^lo', ['10.0.2.1'], False, None),
])
def test_single_candidate_address_exchange(monkeypatch, pattern, peer_ips, same_host, error):
    monkeypatch.delenv('NCCL_SOCKET_FAMILY', raising=False)
    monkeypatch.setattr(transport, 'exchange_routes', Mock(side_effect=AssertionError))
    rows = []

    def gather(record, group, device):
        rows.insert(0, record)
        return rows

    def exchange(rank, host, ifname, ips):
        monkeypatch.setenv('NCCL_SOCKET_IFNAME', ifname)
        monkeypatch.setattr(transport, 'get_host_boot_id', lambda: str(host) * 32)
        monkeypatch.setattr(transport, 'network_interfaces', lambda: [('bond1', ip) for ip in ips])
        return transport.exchange_addresses(None, None, rank)

    monkeypatch.setattr(transport, 'gather_records', gather)
    exchange(1, 0 if same_host else 1, pattern, peer_ips)
    if error:
        with pytest.raises(RuntimeError, match=error):
            exchange(0, 0, '', ['10.0.1.1'])
    else:
        _, chosen, node_id_by_rank = exchange(0, 0, '', ['10.0.1.1'])
        assert node_id_by_rank == ([0, 0] if same_host else [0, 1])
        assert list(map(str, chosen)) == ['10.0.1.1', peer_ips[-1]]


def test_interleaved_nodes_follow_group_rank_order(monkeypatch):
    # Distinct IPs can belong to the same node. Both halves of the boot ID matter.
    hosts = [(7, 2), (1, 2), (7, 2), (7, 1), (1, 2)]
    rows = [[0, hi, lo, 1, 4, 0, 0x0a000001 + rank] for rank, (hi, lo) in enumerate(hosts)]
    monkeypatch.setattr(transport, 'local_addresses', lambda: [ip_address('10.0.0.1')])
    monkeypatch.setattr(transport, 'gather_records', lambda *_: rows)
    for rank in range(len(hosts)):
        _, _, node_id_by_rank = transport.exchange_addresses(None, None, rank)
        assert node_id_by_rank == [0, 1, 0, 2, 1]


def test_address_exchange_reports_missing_rank(monkeypatch):
    monkeypatch.setattr(transport, 'local_addresses', Mock(side_effect=OSError))
    monkeypatch.setattr(transport, 'gather_records', lambda record, *_: [record])
    with pytest.raises(RuntimeError, match='rank 0'):
        transport.exchange_addresses(None, None, 0)


@pytest.mark.parametrize('failed_rank', [None, 0, 1])
def test_port_exchange_after_address_selection(monkeypatch, failed_rank):
    addresses = [ip_address('10.0.0.1'), ip_address('10.0.0.2')]
    monkeypatch.setattr(transport, 'exchange_addresses', Mock(return_value=(42, addresses, [0, 1])))
    factory = Mock()
    monkeypatch.setattr(transport.socket, 'socket', factory)
    sock = factory.return_value
    sock.getsockname.return_value = ('10.0.0.1', 2100)
    if failed_rank == 0:
        sock.bind.side_effect = OSError('bind failed')

    def gather(output, local, group):
        factory.assert_called_once_with(socket.AF_INET, socket.SOCK_STREAM | socket.SOCK_NONBLOCK)
        sock.bind.assert_called_once_with(('10.0.0.1', 0))
        assert local.tolist() == [0 if failed_rank == 0 else 2100]
        output[0] = local[0]
        output[1] = 0 if failed_rank == 1 else 2101

    monkeypatch.setattr(transport.dist, 'all_gather_into_tensor', gather)
    if failed_rank is None:
        magic, listener, endpoints, node_id_by_rank = transport.bootstrap(None, 'cpu', 0, 2)
        assert node_id_by_rank == [0, 1]
        assert magic == 42 and listener is sock
        assert endpoints == [('10.0.0.1', 2100), ('10.0.0.2', 2101)]
        sock.close.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match=f'listener setup failed on rank {failed_rank}'):
            transport.bootstrap(None, 'cpu', 0, 2)
        sock.close.assert_called_once()
    if failed_rank == 0:
        sock.listen.assert_not_called()
    else:
        sock.listen.assert_called_once_with(2)


def test_borrowed_communicator(monkeypatch):
    parent = Mock()
    backend = parent._get_backend.return_value
    backend._comm_ptr.return_value = 123
    monkeypatch.setattr(transport.dist, 'get_rank', Mock(return_value=0))
    monkeypatch.setattr(transport.dist, 'get_world_size', Mock(return_value=2))
    sock = Mock()
    bootstrap = Mock(return_value=(-1, sock, [('127.0.0.1', 2100), ('127.0.0.1', 2101)], [0, 0]))
    monkeypatch.setattr(transport, 'bootstrap', bootstrap)
    monkeypatch.setattr(torch.cuda, 'current_stream', Mock())
    instance = transport.Transport(parent, torch.device('cpu'))
    bootstrap.assert_called_once_with(parent, torch.device('cpu'), 0, 2)
    assert instance.session_id == 'ffffffffffffffff' and instance.listener is sock
    assert instance.node_id_by_rank == [0, 0]
    assert instance.communicator == 123 and instance.backend is backend
    backend.shutdown.assert_not_called()
    backend.abort.assert_not_called()


def test_native_tcp_transport(tmp_path):
    root = Path(__file__).resolve().parents[1]
    binary = tmp_path / 'tcp_transport'
    subprocess.run(['g++', '-std=c++20', '-O2', '-pthread', f'-I{root / "csrc"}',
                    str(root / 'tests/cpp/test_tcp_transport.cpp'), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=15)
