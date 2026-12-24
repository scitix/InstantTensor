"""Linux route queries and TCP address negotiation without a GPU."""
import errno
from ipaddress import ip_address
import socket
import struct
from unittest.mock import Mock

import pytest
import torch

from instanttensor._internal import route, transport


def test_loopback_routes():
    ips = [ip_address('127.0.0.1'), ip_address('127.0.0.2')]
    try:
        routes = route.query_routes(ips)
    except PermissionError:
        pytest.skip('Netlink not permitted')
    assert routes == dict.fromkeys(ips, route.LOCAL)


def route_reply(family, prefix, attrs=b'', kind=route.RTN_UNICAST):
    header = struct.pack('=IHHII', 28 + len(attrs), 24, 0, 7, 123)
    payload = struct.pack('=8BI', family, prefix, 0, 0, 254, 2, 0, kind, 0)
    return header + payload + attrs, (0, 0)


@pytest.mark.parametrize('destination,prefix,attrs,expected', [
    ('10.2.3.4', 16, b'', route.DIRECT),
    ('10.2.3.4', 1, route.attribute(5, bytes(4)), 1),
    ('10.2.3.4', 32, route.attribute(5, bytes(4)), 32),
    ('10.2.3.4', 0, route.attribute(5, bytes(4)), route.DEFAULT),
    ('10.2.3.4', 0, b'', route.DEFAULT),
    ('fd01::2', 64, route.attribute(4, bytes(4)), route.DIRECT),
    ('fd01::2', 96, route.attribute(4, bytes(4)) + route.attribute(18, bytes(6)), 96),
    ('fd01::2', 128, route.attribute(5, bytes(16)), 128),
])
def test_route_request(destination, prefix, attrs, expected):
    dst = ip_address(destination)
    family = socket.AF_INET if dst.version == 4 else socket.AF_INET6
    sock = Mock()
    sock.recvfrom.return_value = route_reply(family, prefix, attrs)
    assert route.lookup_route(sock, dst, 7) == expected
    request, target = sock.sendto.call_args.args
    assert target == (0, 0)
    assert struct.unpack_from('=IHHII', request) == (len(request), 26, 1, 7, 0)
    assert struct.unpack_from('=8BI', request, 16) == (family, dst.max_prefixlen, 0, 0, 0, 0, 0, 0, 0x2000)
    # Only RTA_DST and RTA_IP_PROTO, with no RTA_SRC.
    assert request[28:] == route.attribute(1, dst.packed) + struct.pack('=HHBxxx', 5, 27, socket.IPPROTO_TCP)


@pytest.mark.parametrize('kind,resolved,expected', [
    (9, route.attribute(5, bytes(4)), 24),
    (30, route.attribute(4, bytes(4)), route.DIRECT),
    (30, route.attribute(30, bytes(4)), 24),
])
def test_resolve_nexthop(kind, resolved, expected):
    sock = Mock()
    sock.recvfrom.side_effect = [route_reply(socket.AF_INET, 24, route.attribute(kind, bytes(8))),
                                 route_reply(socket.AF_INET, 32, resolved)]
    dst = ip_address('10.2.0.1')
    assert route.lookup_route(sock, dst, 7) == expected
    assert [struct.unpack_from('=I', call.args[0], 24)[0] for call in sock.sendto.call_args_list] == [0x2000, 0]


def test_blackhole_route():
    sock = Mock()
    sock.recvfrom.return_value = route_reply(socket.AF_INET, 24, kind=6)
    dst = ip_address('10.2.0.1')
    assert route.lookup_route(sock, dst, 7) == route.UNREACHABLE


def test_route_errors():
    sock = Mock()
    dst = ip_address('10.2.0.1')
    for error in (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.EACCES):
        sock.recvfrom.return_value = (struct.pack('=IHHIIi', 20, 2, 0, 1, 0, -error), (0, 0))
        assert route.lookup_route(sock, dst, 1) == route.UNREACHABLE
    sock.recvfrom.return_value = (struct.pack('=IHHIIi', 20, 2, 0, 1, 0, -errno.EPERM), (0, 0))
    with pytest.raises(PermissionError):
        route.lookup_route(sock, dst, 1)
    with pytest.raises(RuntimeError, match='Unexpected'):
        route.lookup_route(sock, dst, 2)


def test_best_incoming_scores_and_interface_order():
    a, b, c, d = map(ip_address, ['10.1.0.1', '10.1.0.2', '10.2.0.1', '10.2.0.2'])
    candidates = [[a, b], [c, d]]
    scores = {a: 8, b: 24, c: 0, d: -1}
    # Even though rank 1 needs a default route, rank 0 still picks its best IP.
    assert route.select_routed_addresses(candidates, scores) == [b, c]
    scores[a] = 24
    assert route.select_routed_addresses(candidates, scores) == [a, c]
    scores[c] = -1
    with pytest.raises(RuntimeError, match='No bidirectional'):
        route.select_routed_addresses(candidates, scores)


def test_common_family_maximizes_worst_score():
    a, b, c, d = map(ip_address, ['10.1.0.1', 'fd01::1', 'fd02::1', '10.2.0.1'])
    candidates = [[a, b], [c, d]]
    scores = {a: 129, b: 128, c: 128, d: 24}
    assert route.select_routed_addresses(candidates, scores) == [b, c]
    scores[d] = 129
    assert route.select_routed_addresses(candidates, scores) == [a, d]
    scores[b] = scores[c] = 129
    assert route.select_routed_addresses(candidates, scores) == [a, d]
    scores[a] = -1
    assert route.select_routed_addresses(candidates, scores) == [b, c]


def test_exchange_destination_minimum(monkeypatch):
    ips = list(map(ip_address, ['10.1.0.1', '10.1.0.2', '10.2.0.1', '10.3.0.1', '10.3.0.2']))
    candidates = [ips[:2], ips[2:3], ips[3:]]
    group = Mock()
    monkeypatch.setattr(transport.dist, 'get_world_size', Mock(return_value=3))
    # Rank 0's first IP has only a /8 route from rank 2. Rank 0 can reach
    # both IPs on rank 2, but rank 1 can only reach its second one.
    rows = [[130, 130, 16, 129, 24], [129, 24, 130, -1, 8], [8, 16, 24, 130, 130]]
    for rank, row in enumerate(rows):
        targets = [ip for ip in ips if ip not in candidates[rank]]
        query = Mock(return_value={ip: score for ip, score in zip(ips, row) if ip in targets})
        monkeypatch.setattr(route, 'query_routes', query)

        def reduce_scores(record, op, group):
            assert record.tolist() == [3, *row]
            record[1:] = torch.tensor(rows).amin(dim=0)

        collective = Mock(side_effect=reduce_scores)
        monkeypatch.setattr(transport.dist, 'all_reduce', collective)
        selected = transport.exchange_routes(group, 'cpu', rank, [0, 1, 2], candidates)
        assert selected == [ips[1], ips[2], ips[4]]
        query.assert_called_once_with(targets)
        collective.assert_called_once()
        assert collective.call_args.kwargs == {'op': torch.distributed.ReduceOp.MIN, 'group': group}


@pytest.mark.parametrize('hosts,expected', [([0, 0, 0], 130), ([0, 1, 1], -1)])
def test_exchange_shared_addresses(monkeypatch, hosts, expected):
    local, peer, unused = map(ip_address, ['10.1.0.1', '10.1.0.2', 'fd00::1'])
    candidates = [[local, unused, peer], [local, peer], [local, peer]]
    monkeypatch.setattr(transport.dist, 'get_world_size', Mock(return_value=3))
    query = Mock(return_value={})
    monkeypatch.setattr(route, 'query_routes', query)

    def reduce_scores(record, op, group):
        assert record.tolist() == [3, expected, expected]

    monkeypatch.setattr(transport.dist, 'all_reduce', reduce_scores)
    if expected < 0:
        with pytest.raises(RuntimeError, match='No bidirectional'):
            transport.exchange_routes(None, 'cpu', 0, hosts, candidates)
    else:
        assert transport.exchange_routes(None, 'cpu', 0, hosts, candidates) == [local] * 3
    query.assert_called_once_with([])


def test_exchange_deduplicates_remote_ips_and_rejects_foreign_local_routes(monkeypatch):
    local, peer, bridge = map(ip_address, ['10.1.0.1', '10.2.0.1', '172.17.0.1'])
    candidates = [[local], [bridge, peer], [bridge, peer]]
    monkeypatch.setattr(transport.dist, 'get_world_size', Mock(return_value=3))
    query = Mock(return_value={bridge: route.LOCAL, peer: route.DIRECT})
    monkeypatch.setattr(route, 'query_routes', query)

    def reduce_scores(record, op, group):
        assert record.tolist() == [3, 130, -1, 129]

    monkeypatch.setattr(transport.dist, 'all_reduce', reduce_scores)
    assert transport.exchange_routes(None, 'cpu', 0, [0, 1, 1], candidates) == [local, peer, peer]
    query.assert_called_once_with([bridge, peer])


def test_no_common_family_skips_lookup(monkeypatch):
    candidates = [[ip_address('10.1.0.1'), ip_address('10.1.0.2')], [ip_address('fd01::1')]]
    monkeypatch.setattr(route, 'query_routes', Mock(side_effect=AssertionError))
    with pytest.raises(RuntimeError, match='No common TCP address family'):
        transport.exchange_routes(None, 'cpu', 0, [0, 1], candidates)


@pytest.mark.parametrize('rank', [0, 1])
def test_collective_on_route_query_failure(monkeypatch, rank):
    local, first, second = map(ip_address, ['10.0.0.1', '10.1.0.1', '10.1.0.2'])
    candidates = [[local], [first, second]]
    monkeypatch.setattr(transport.dist, 'get_world_size', Mock(return_value=2))
    query = Mock(side_effect=OSError('netlink unavailable')) if rank == 1 else Mock(return_value={first: 0, second: 0})
    monkeypatch.setattr(route, 'query_routes', query)

    def reduce_scores(record, op, group):
        assert record[0].item() == (1 if rank == 1 else 2)
        record[0] = 1

    collective = Mock(side_effect=reduce_scores)
    monkeypatch.setattr(transport.dist, 'all_reduce', collective)
    with pytest.raises(RuntimeError, match='route lookup failed on rank 1'):
        transport.exchange_routes(None, 'cpu', rank, [0, 1], candidates)
    collective.assert_called_once()
