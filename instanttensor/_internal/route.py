"""Destination-based Linux route lookups for the TCP control connections."""
import errno
import os
import socket
import struct


# Linux UAPI: linux/netlink.h and linux/rtnetlink.h.
NLMSG = struct.Struct('=IHHII')
RTMSG = struct.Struct('=8BI')
NLM_F_REQUEST = 1
NLMSG_ERROR = 2
RTM_NEWROUTE = 24
RTM_GETROUTE = 26
RTM_F_FIB_MATCH = 0x2000
RTA_DST = 1
RTA_GATEWAY = 5
RTA_MULTIPATH = 9
RTA_VIA = 18
RTA_IP_PROTO = 27
RTA_NH_ID = 30
RTN_UNICAST = 1
RTN_LOCAL = 2

UNREACHABLE = -1
DEFAULT = 0
# Scores 1 through 128 are the matched prefix lengths of routes via a gateway.
DIRECT = 129
LOCAL = 130  # Valid only within a host.


def attribute(kind, data):
    length = 4 + len(data)
    return struct.pack('=HH', length, kind) + data + bytes(-length % 4)


def route_attributes(reply):
    """Read the aligned rtattr headers following the route message."""
    offset = NLMSG.size + RTMSG.size
    kinds = set()
    while offset < len(reply):
        length, kind = struct.unpack_from('=HH', reply, offset)
        if length < 4 or offset + length > len(reply):
            raise RuntimeError("Invalid Netlink route attribute")
        kinds.add(kind & 0x3fff)  # Ignore nested and network byte order flags.
        offset += (length + 3) & ~3
    return kinds


def request_route(sock, destination, sequence, flags):
    family = socket.AF_INET if destination.version == 4 else socket.AF_INET6
    bits = len(destination.packed) * 8
    request = (RTMSG.pack(family, bits, 0, 0, 0, 0, 0, 0, flags)
               + attribute(RTA_DST, destination.packed)
               + attribute(RTA_IP_PROTO, bytes([socket.IPPROTO_TCP])))
    header = NLMSG.pack(NLMSG.size + len(request), RTM_GETROUTE, NLM_F_REQUEST, sequence, 0)
    sock.sendto(header + request, (0, 0))

    # One outstanding request on a private socket, without multicast groups.
    reply, sender = sock.recvfrom(65536)
    size, kind, _, seq, _ = NLMSG.unpack_from(reply)
    if sender[0] != 0 or seq != sequence or size != len(reply):
        raise RuntimeError("Unexpected Netlink route reply")
    if kind == NLMSG_ERROR:
        error = -struct.unpack_from('=i', reply, NLMSG.size)[0]
        if error in (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.EACCES, errno.EINVAL,
                     errno.ESRCH, errno.ENETDOWN, errno.EADDRNOTAVAIL):
            return None
        raise OSError(error, os.strerror(error))
    if kind != RTM_NEWROUTE:
        raise RuntimeError(f"Unexpected Netlink route message {kind}")
    reply_family, prefix, _, _, _, _, _, route_type, _ = RTMSG.unpack_from(reply, NLMSG.size)
    if reply_family != family or prefix > bits:
        raise RuntimeError("Invalid Netlink route prefix")
    return route_type, prefix, reply


def lookup_route(sock, destination, sequence):
    """Score the TCP route to a destination without specifying a source IP."""
    # Keep the FIB prefix when resolving multipath or named nexthops.
    # A resolved destination can report /32 or /128 regardless of the route.
    matched_prefix = None
    for flags in (RTM_F_FIB_MATCH, 0):
        result = request_route(sock, destination, sequence, flags)
        if result is None:
            return UNREACHABLE
        route_type, prefix, reply = result
        if route_type == RTN_LOCAL:
            return LOCAL
        if route_type != RTN_UNICAST:
            return UNREACHABLE
        if matched_prefix is None:
            matched_prefix = prefix
            if matched_prefix == 0:
                return DEFAULT
        attrs = route_attributes(reply)
        if RTA_GATEWAY in attrs or RTA_VIA in attrs:
            return matched_prefix
        if RTA_MULTIPATH not in attrs and RTA_NH_ID not in attrs:
            return DIRECT
    # An unresolved nexthop cannot establish that the path is direct.
    return matched_prefix


def query_routes(destinations):
    """Query each distinct peer IP once, regardless of local interface count."""
    if not destinations:
        return {}
    with socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, socket.NETLINK_ROUTE) as sock:
        sock.settimeout(2)
        return {ip: lookup_route(sock, ip, sequence)
                for sequence, ip in enumerate(destinations, start=1)}


def select_routed_addresses(candidates, scores):
    """Pick the best incoming route score per rank within a common IP family."""
    solutions = []
    for version in dict.fromkeys(ip.version for ip in candidates[0]):
        # max keeps the first candidate on ties, preserving interface priority.
        selected = [max((ip for ip in addresses if ip.version == version), key=scores.get)
                    for addresses in candidates]
        worst = min(scores[ip] for ip in selected)
        if worst != UNREACHABLE:
            solutions.append((worst, -candidates[0].index(selected[0]), selected))
    if not solutions:
        raise RuntimeError("No bidirectional TCP routes across ranks. Check NCCL_SOCKET_IFNAME and NCCL_SOCKET_FAMILY")
    return max(solutions)[2]
