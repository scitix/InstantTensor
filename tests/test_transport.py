from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from ipaddress import ip_address, ip_interface, ip_network
from pathlib import Path
import socket
import subprocess
from threading import Event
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
    monkeypatch.setattr(transport, 'network_interfaces', lambda: [
        (name, ip, 'ffff:ffff:ffff:ffff::' if ':' in ip else '255.255.255.0')
        for name, ip in interfaces])
    addresses = transport.local_addresses()
    assert [str(addr.ip) for addr in addresses] == expected
    assert all(addr.network.prefixlen == (24 if addr.version == 4 else 64) for addr in addresses)


def test_network_interfaces(monkeypatch):
    monkeypatch.setattr(transport.psutil, 'net_if_stats', lambda: {
        'up': Mock(isup=True), 'down': Mock(isup=False)})
    monkeypatch.setattr(transport.psutil, 'net_if_addrs', lambda: {
        'up': [Mock(family=socket.AF_INET, address='10.0.0.1', netmask='255.255.255.0'),
               Mock(family=socket.AF_INET6, address='fd00::1', netmask='ffff:ffff:ffff:ffff::'),
               Mock(family=socket.AF_PACKET)],
        'down': [Mock(family=socket.AF_INET)],
        'new': [Mock(family=socket.AF_INET)]})
    assert transport.network_interfaces() == [
        ('up', '10.0.0.1', '255.255.255.0'), ('up', 'fd00::1', 'ffff:ffff:ffff:ffff::')]


def test_address_exchange_uses_first_common_subnet_on_rank_zero(monkeypatch):
    # Rank 0 prefers IPv6. Other ranks prefer IPv4. The first subnet on
    # rank 0 is missing on rank 2. No socket should be opened at this stage.
    random_bytes = Mock(return_value=b'\x80' + bytes(7))
    monkeypatch.setattr(transport.os, 'urandom', random_bytes)
    monkeypatch.setattr(transport, 'get_host_boot_id', lambda: '0' * 32)
    monkeypatch.setattr(transport.socket, 'socket', Mock(side_effect=AssertionError))
    addresses = [
        ['192.168.0.1/16', 'fd00::1/64', 'fd00::4/64', '10.0.0.1/24'],
        ['10.0.0.2/24', '192.168.0.2/16', 'fd00::2/64'],
        ['10.0.0.3/24', 'fd00::3/64'],
    ]
    rows = []

    def gather(record, group, device):
        rows.append(record)
        return rows

    monkeypatch.setattr(transport, 'gather_records', gather)
    for rank, values in enumerate(addresses):
        monkeypatch.setattr(transport, 'local_addresses', Mock(return_value=list(map(ip_interface, values))))
        transport.exchange_addresses(None, None, rank)
    random_bytes.assert_called_once_with(8)
    assert [row[0] for row in rows] == [-(1 << 63), 0, 0]
    assert [row[3] for row in rows] == [3, 3, 2]
    rows[-1].extend([0] * 4)
    monkeypatch.setattr(transport, 'gather_records', lambda *args: rows)
    magic, chosen = transport.exchange_addresses(None, None, 2)
    assert magic == -(1 << 63)
    assert list(map(str, chosen)) == ['fd00::1', 'fd00::2', 'fd00::3']


def test_disjoint_subnets_and_duplicate_host_addresses():
    lo = ip_network('127.0.0.0/8')
    candidates = [
        {ip_network('10.0.0.0/24'): '10.0.0.1', lo: '127.0.0.1'},
        {ip_network('10.0.1.0/24'): '10.0.1.1', lo: '127.0.0.1'},
    ]
    with pytest.raises(RuntimeError, match='No common TCP subnet'):
        transport.select_subnet([1, 2], candidates)
    assert transport.select_subnet([1, 1], candidates) == lo


@pytest.mark.parametrize('pattern,peer_ips,same_host,error', [
    ('bond1', ['10.0.2.1'], False, None),
    ('=bond1', ['10.0.1.1'], True, None),
    ('bond1', ['10.0.1.1'], False, 'same TCP address'),
    ('bond1', ['fd00::1'], False, 'same IP family'),
    ('', ['10.0.2.1'], False, None),
    ('^lo', ['10.0.2.1'], False, None),
    # Two addresses on the same subnet still count as two candidates.
    ('bond1', ['10.0.2.1', '10.0.2.2'], False, 'No common TCP subnet'),
    ('bond1', ['10.0.2.1', '10.0.1.2'], False, None),
])
def test_single_candidate_address_exchange(monkeypatch, pattern, peer_ips, same_host, error):
    monkeypatch.delenv('NCCL_SOCKET_FAMILY', raising=False)
    rows = []

    def gather(record, group, device):
        rows.insert(0, record)
        return rows

    def exchange(rank, host, ifname, ips):
        monkeypatch.setenv('NCCL_SOCKET_IFNAME', ifname)
        monkeypatch.setattr(transport, 'get_host_boot_id', lambda: str(host) * 32)
        monkeypatch.setattr(transport, 'network_interfaces', lambda: [
            ('bond1', ip, 'ffff:ffff:ffff:ffff::' if ':' in ip else '255.255.255.0') for ip in ips])
        return transport.exchange_addresses(None, None, rank)

    # Rank 0 must account for the peer's candidate count even though its
    # own IP is unambiguous.
    monkeypatch.setattr(transport, 'gather_records', gather)
    exchange(1, 0 if same_host else 1, pattern, peer_ips)
    if error:
        with pytest.raises(RuntimeError, match=error):
            exchange(0, 0, '', ['10.0.1.1'])
    else:
        _, chosen = exchange(0, 0, '', ['10.0.1.1'])
        assert list(map(str, chosen)) == ['10.0.1.1', peer_ips[-1]]


def test_address_exchange_reports_missing_rank(monkeypatch):
    monkeypatch.setattr(transport, 'local_addresses', Mock(side_effect=OSError))
    monkeypatch.setattr(transport, 'gather_records', lambda record, *_: [record])
    with pytest.raises(RuntimeError, match='rank 0'):
        transport.exchange_addresses(None, None, 0)


@pytest.mark.parametrize('failed_rank', [None, 0, 1])
def test_port_exchange_after_subnet_selection(monkeypatch, failed_rank):
    addresses = [ip_address('10.0.0.1'), ip_address('10.0.0.2')]
    monkeypatch.setattr(transport, 'exchange_addresses', Mock(return_value=(42, addresses)))
    factory = Mock()
    monkeypatch.setattr(transport.socket, 'socket', factory)
    listener = factory.return_value
    listener.getsockname.return_value = ('10.0.0.1', 2100)
    if failed_rank == 0:
        listener.bind.side_effect = OSError('bind failed')

    def gather(output, local, group):
        assert local.tolist() == [0 if failed_rank == 0 else 2100]
        if failed_rank != 0:
            listener.listen.assert_called_once_with(2)
        output[0] = local[0]
        output[1] = 0 if failed_rank == 1 else 2101

    monkeypatch.setattr(transport.dist, 'all_gather_into_tensor', gather)
    if failed_rank is None:
        magic, sock, endpoints = transport.bootstrap(None, 'cpu', 0, 2)
        assert magic == 42 and sock is listener
        assert endpoints == [('10.0.0.1', 2100), ('10.0.0.2', 2101)]
        listener.close.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match=f'listen failed on rank {failed_rank}'):
            transport.bootstrap(None, 'cpu', 0, 2)
        listener.close.assert_called_once()
    factory.assert_called_once_with(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind.assert_called_once_with(('10.0.0.1', 0))


@pytest.fixture
def borrowed_transport(monkeypatch):
    parent = Mock()
    backend = parent._get_backend.return_value
    backend._comm_ptr.return_value = 123
    monkeypatch.setattr(transport.dist, 'get_rank', Mock(return_value=0))
    monkeypatch.setattr(transport.dist, 'get_world_size', Mock(return_value=2))
    listener = Mock()
    bootstrap = Mock(return_value=(-1, listener, [('127.0.0.1', 2100), ('127.0.0.1', 2101)]))
    monkeypatch.setattr(transport, 'bootstrap', bootstrap)
    monkeypatch.setattr(torch.cuda, 'current_stream', Mock())
    instance = transport.Transport(parent, torch.device('cpu'))
    bootstrap.assert_called_once_with(parent, torch.device('cpu'), 0, 2)
    assert instance.session_id == 'ffffffffffffffff' and instance.listener is listener
    assert instance.communicator == 123
    return instance


def test_borrowed_communicator(borrowed_transport):
    instance = borrowed_transport
    backend = instance.backend
    instance.close()
    instance.listener.close.assert_called_once()
    backend.shutdown.assert_not_called()
    backend.abort.assert_not_called()
    instance.abort()
    instance.abort()
    backend.abort.assert_called_once()


@pytest.mark.parametrize('abort_fails', [False, True])
def test_close_waits_for_communicator_abort(borrowed_transport, monkeypatch, abort_fails):
    from instanttensor._internal.loader import safe_open

    instance = borrowed_transport
    native = Mock()
    loader = Mock(_invalidated=False, loader_handle=native, transport=instance,
                  borrowed_stream=None, trace=None)
    monkeypatch.setattr(torch.cuda, 'device', nullcontext)
    monkeypatch.delenv('INSTANTTENSOR_DEBUG', raising=False)
    close_requested, abort_started, allow_abort = Event(), Event(), Event()
    native.request_close.side_effect = close_requested.set

    def run_tcp(listener, magic, endpoints, abort):
        # Delay processing FAILED until the foreground has entered close.
        assert close_requested.wait(5)
        abort()

    def abort_backend():
        abort_started.set()
        assert allow_abort.wait(5)
        if abort_fails:
            raise RuntimeError('injected abort failure')

    instance.backend.abort.side_effect = abort_backend
    native.run_tcp.side_effect = run_tcp
    instance.start(native)
    with ThreadPoolExecutor(max_workers=1) as pool:
        closing = pool.submit(safe_open._close, loader)
        try:
            assert abort_started.wait(5)
            assert not instance.aborted
            native.close.assert_not_called()
        finally:
            allow_abort.set()
        if abort_fails:
            with pytest.raises(RuntimeError, match='injected abort failure'):
                closing.result(timeout=5)
            native.fail.assert_called_once()
        else:
            closing.result(timeout=5)
    native.close.assert_called_once_with(not abort_fails)
    instance.backend.abort.assert_called_once()


def test_native_tcp_transport(tmp_path):
    root = Path(__file__).resolve().parents[1]
    binary = tmp_path / 'tcp_transport'
    subprocess.run(['g++', '-std=c++20', '-O2', '-pthread', f'-I{root / "csrc"}',
                    str(root / 'tests/cpp/test_tcp_transport.cpp'), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=15)
