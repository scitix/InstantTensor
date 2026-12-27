"""Select TCP addresses and exchange bound ports on the parent group."""
from ipaddress import ip_address, IPv4Address, IPv6Address
import os
import socket
import struct
import uuid

import psutil
import torch
import torch.distributed as dist

from . import route
from .cgroup import gather_records, get_host_boot_id


def env_socket_ifname():
    return os.environ.get('NCCL_SOCKET_IFNAME', '')


def env_socket_family():
    return os.environ.get('NCCL_SOCKET_FAMILY')


def interface_priority(name):
    if name.startswith('ib'):
        return 0
    for priority, prefix in enumerate(('docker', 'lo', 'virbr'), start=2):
        if name.startswith(prefix):
            return priority
    return 1


def network_interfaces():
    stats = psutil.net_if_stats()
    return [
        (name, addr.address)
        for name, addresses in psutil.net_if_addrs().items()
        if name in stats and stats[name].isup
        for addr in addresses
        if addr.family in (socket.AF_INET, socket.AF_INET6)
    ]


def local_addresses():
    """List candidate bind addresses in NCCL socket interface priority order."""
    family = env_socket_family()
    version = {'AF_INET': 4, 'AF_INET6': 6}.get(family)
    pattern = env_socket_ifname()
    exclude = pattern.startswith('^')
    names = pattern.removeprefix('^')
    exact = names.startswith('=')
    names = tuple(names.removeprefix('=').split(','))
    interfaces = network_interfaces()
    if not pattern:
        interfaces.sort(key=lambda item: interface_priority(item[0]))
    addresses = []
    for name, text in interfaces:
        if pattern:
            matched = name in names if exact else name.startswith(names)
            if matched == exclude:
                continue
        address = ip_address(text)
        if version and address.version != version:
            continue
        # A link-local IPv6 scope ID on one host has no meaning on another.
        if address.is_link_local and (address.version == 6 or not pattern):
            continue
        addresses.append(address)
    return addresses


def unique_ip_owners(hosts, ips):
    # Ranks on one host can share an IP. Different hosts may advertise
    # identical loopback or bridge addresses.
    owners = {}
    return all(owners.setdefault(ip, host) == host for host, ip in zip(hosts, ips))


def exchange_routes(group, device, rank, hosts, candidates):
    # All ranks reduce the same ordered list of IPs in shared address families.
    families = set.intersection(*({ip.version for ip in addresses} for addresses in candidates))
    if not families:
        raise RuntimeError("No common TCP address family across ranks. Check NCCL_SOCKET_FAMILY")
    candidates = [[ip for ip in addresses if ip.version in families] for addresses in candidates]
    destinations = list(dict.fromkeys(ip for addresses in candidates for ip in addresses))
    local_ips = set(candidates[rank])
    foreign_ips = {ip for host, addresses in zip(hosts, candidates)
                   if host != hosts[rank] for ip in addresses}
    world_size = dist.get_world_size(group)
    error = None
    try:
        routes = route.query_routes([ip for ip in destinations if ip not in local_ips])
        # Our own addresses impose no constraint. A local route to another
        # host's IP would deliver to this host instead, so reject it.
        scores = []
        for ip in destinations:
            score = route.LOCAL if ip in local_ips else routes[ip]
            if score == route.LOCAL and ip in foreign_ips:
                score = route.UNREACHABLE
            scores.append(score)
    except Exception as exc:
        error = exc
        scores = [route.UNREACHABLE] * len(destinations)

    # Reduce the first failing rank alongside the worst route to each IP.
    status = rank if error is not None else world_size
    record = torch.tensor([status, *scores], dtype=torch.int32, device=device)
    dist.all_reduce(record, op=dist.ReduceOp.MIN, group=group)
    failed_rank, *scores = record.tolist()
    if failed_rank != world_size:
        raise RuntimeError(f"TCP route lookup failed on rank {failed_rank}") from error
    return route.select_routed_addresses(candidates, dict(zip(destinations, scores)))


def exchange_addresses(group, device, rank):
    try:
        local = local_addresses()
        magic = int.from_bytes(os.urandom(8), 'big', signed=True) if rank == 0 else 0
        host = uuid.UUID(get_host_boot_id()).bytes
        record = [magic, *struct.unpack('!qq', host), len(local)]
        for ip in local:
            record.extend((ip.version, *struct.unpack('!qq', ip.packed.rjust(16, b'\0'))))
    except (OSError, RuntimeError, ValueError):
        record = [0, 0, 0, 0]  # All ranks must still enter the collective.

    rows = gather_records(record, group, device)
    node_id_by_boot_id = {}
    node_id_by_rank, candidates = [], []
    for peer, (_, host_hi, host_lo, count, *values) in enumerate(rows):
        if not count:
            raise RuntimeError(f"No usable TCP address on rank {peer}. Check NCCL_SOCKET_IFNAME and NCCL_SOCKET_FAMILY")
        # The gather is ordered by group rank, so every peer assigns the same
        # dense IDs even when ranks on a node are interleaved.
        node_id = node_id_by_boot_id.setdefault((host_hi, host_lo), len(node_id_by_boot_id))
        node_id_by_rank.append(node_id)
        addresses = []
        for offset in range(0, count * 3, 3):
            version, high, low = values[offset:offset + 3]
            packed = struct.pack('!qq', high, low)
            addresses.append(IPv4Address(packed[-4:]) if version == 4 else IPv6Address(packed))
        candidates.append(addresses)

    if all(len(addresses) == 1 for addresses in candidates):
        ips = [addresses[0] for addresses in candidates]
        if len({ip.version for ip in ips}) != 1:
            raise RuntimeError("TCP addresses must use the same IP family across ranks. Check NCCL_SOCKET_FAMILY")
        if not unique_ip_owners(node_id_by_rank, ips):
            raise RuntimeError("Different hosts selected the same TCP address. Check NCCL_SOCKET_IFNAME")
    else:
        ips = exchange_routes(group, device, rank, node_id_by_rank, candidates)
    return rows[0][0], ips, node_id_by_rank


def bootstrap(group, device, rank, world_size):
    magic, addresses, node_id_by_rank = exchange_addresses(group, device, rank)
    local_ip = addresses[rank]
    family = socket.AF_INET6 if local_ip.version == 6 else socket.AF_INET
    listener = None
    error = None
    try:
        try:
            listener = socket.socket(family, socket.SOCK_STREAM | socket.SOCK_NONBLOCK)
            listener.bind((str(local_ip), 0))
            # Peers may connect as soon as they finish the final parameter check.
            listener.listen(world_size)
            port = listener.getsockname()[1]
        except OSError as exc:
            # Port zero signals failure to all peers in the port exchange.
            error = exc
            port = 0

        ports = torch.empty(world_size, dtype=torch.int32, device=device)
        local_port = torch.tensor([port], dtype=torch.int32, device=device)
        dist.all_gather_into_tensor(ports, local_port, group=group)
        ports = ports.tolist()
        if 0 in ports:
            peer = ports.index(0)
            raise RuntimeError(f"TCP listener setup failed on rank {peer} ({addresses[peer]})") from error
        endpoints = [(str(ip), port) for ip, port in zip(addresses, ports)]
        return magic, listener, endpoints, node_id_by_rank
    except BaseException:
        if listener is not None:
            listener.close()
        raise


class Transport:
    """Bootstrap the native TCP worker and borrow the parent's NCCL communicator."""

    def __init__(self, parent, device):
        self.rank = dist.get_rank(parent)
        self.world_size = dist.get_world_size(parent)
        self.magic, self.listener, self.endpoints, self.node_id_by_rank = bootstrap(
            parent, device, self.rank, self.world_size)
        try:
            self.session_id = struct.pack('!q', self.magic).hex()
            self.backend = parent._get_backend(device)
            torch.cuda.current_stream(device).synchronize()
            self.communicator = self.backend._comm_ptr()
        except BaseException:
            self.listener.close()
            raise
