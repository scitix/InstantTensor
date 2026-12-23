"""Exchange TCP listeners on the parent group. C++ connects on first send."""
from ipaddress import ip_address, ip_interface, IPv4Address, IPv6Address
import os
import socket
import struct
import threading
import uuid

import psutil
import torch
import torch.distributed as dist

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
        (name, addr.address, addr.netmask)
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
    for name, text, netmask in interfaces:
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
        prefix = bin(int(ip_address(netmask))).count('1') if netmask else address.max_prefixlen
        addresses.append(ip_interface((address, prefix)))
    return addresses


def unique_ip_owners(hosts, ips):
    # Ranks on one host can share an IP. Different hosts may advertise
    # identical loopback or bridge addresses.
    owners = {}
    return all(owners.setdefault(ip, host) == host for host, ip in zip(hosts, ips))


def select_subnet(hosts, candidates):
    # Dict insertion order preserves rank 0's interface preference.
    for network in candidates[0]:
        if not all(network in options for options in candidates):
            continue
        if unique_ip_owners(hosts, (options[network] for options in candidates)):
            return network
    raise RuntimeError("No common TCP subnet across ranks. Check NCCL_SOCKET_IFNAME and NCCL_SOCKET_FAMILY")


def exchange_addresses(group, device, rank):
    # Exchange one candidate IP per subnet before opening any sockets.
    candidates = {}
    try:
        local = local_addresses()
        # Count before collapsing multiple IPs on the same subnet.
        single_candidate = len(local) == 1
        for address in local:
            candidates.setdefault(address.network, address.ip)
        magic = int.from_bytes(os.urandom(8), 'big', signed=True) if rank == 0 else 0
        host = uuid.UUID(get_host_boot_id()).bytes
        record = [magic, *struct.unpack('!qq', host), len(candidates), int(single_candidate)]
        for network, ip in candidates.items():
            record.extend((network.version, *struct.unpack('!qq', ip.packed.rjust(16, b'\0')), network.prefixlen))
    except (OSError, RuntimeError, ValueError):
        record = [0, 0, 0, 0, 0]  # All ranks must still enter the collective.

    rows = gather_records(record, group, device)
    hosts, addresses = [], []
    all_single_candidate = True
    for peer, (_, host_hi, host_lo, count, single_candidate, *values) in enumerate(rows):
        if not count:
            raise RuntimeError(f"No usable TCP address on rank {peer}. Check NCCL_SOCKET_IFNAME and NCCL_SOCKET_FAMILY")
        hosts.append((host_hi, host_lo))
        all_single_candidate = all_single_candidate and single_candidate
        options = {}
        for offset in range(0, count * 4, 4):
            version, high, low, prefix = values[offset:offset + 4]
            packed = struct.pack('!qq', high, low)
            ip = IPv4Address(packed[-4:]) if version == 4 else IPv6Address(packed)
            options[ip_interface((ip, prefix)).network] = ip
        addresses.append(options)
    if all_single_candidate:
        ips = [next(iter(options.values())) for options in addresses]
        if len({ip.version for ip in ips}) != 1:
            raise RuntimeError("TCP addresses must use the same IP family across ranks. Check NCCL_SOCKET_FAMILY")
        if not unique_ip_owners(hosts, ips):
            raise RuntimeError("Different hosts selected the same TCP address. Check NCCL_SOCKET_IFNAME")
        return rows[0][0], ips
    network = select_subnet(hosts, addresses)
    return rows[0][0], [options[network] for options in addresses]


def bootstrap(group, device, rank, world_size):
    magic, addresses = exchange_addresses(group, device, rank)
    local_ip = addresses[rank]
    listener = None
    error = None
    try:
        try:
            family = socket.AF_INET6 if local_ip.version == 6 else socket.AF_INET
            listener = socket.socket(family, socket.SOCK_STREAM)
            listener.bind((str(local_ip), 0))
            listener.listen(world_size)
            listener.setblocking(False)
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
            raise RuntimeError(f"TCP listen failed on rank {peer} ({addresses[peer]})") from error
        return magic, listener, [(str(ip), port) for ip, port in zip(addresses, ports)]
    except BaseException:
        if listener is not None:
            listener.close()
        raise


class Transport:
    def __init__(self, parent, device):
        self.rank = dist.get_rank(parent)
        self.world_size = dist.get_world_size(parent)
        self.magic, self.listener, self.endpoints = bootstrap(parent, device, self.rank, self.world_size)
        self.session_id = struct.pack('!q', self.magic).hex()
        self.connected_peers = []
        self.thread = None
        self.abort_error = None
        self.aborted = False
        self.error = None
        try:
            # The address collective initialized the parent's communicator.
            self.backend = parent._get_backend(device)
            torch.cuda.current_stream(device).synchronize()
            self.communicator = self.backend._comm_ptr()
        except BaseException:
            self.close()
            raise

    def abort(self):
        # Only the TCP thread aborts the borrowed group, on runtime failure.
        if self.aborted or self.abort_error is not None:
            return
        try:
            self.backend.abort()
        except BaseException as error:
            self.abort_error = f"NCCL communicator abort failed: {error}"
        else:
            self.aborted = True

    def start(self, native):
        def run():
            try:
                self.connected_peers = native.run_tcp(
                    self.listener.fileno(), self.magic, self.endpoints, self.abort)
            except BaseException as error:
                self.error = f"TCP control transport failed: {error}"
                native.fail(self.error)
                self.abort()
            finally:
                if self.abort_error is not None:
                    native.fail(self.abort_error)
                self.listener.close()

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def close(self):
        if self.thread:
            self.thread.join()
        self.listener.close()
        if self.abort_error is not None:
            raise RuntimeError(self.abort_error)
        if self.error:
            raise RuntimeError(self.error)
