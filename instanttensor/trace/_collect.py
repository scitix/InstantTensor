"""Join rank-local records by tensor ID and transfer hop, without importing the loader."""
import json
from collections import defaultdict
from math import ceil
from pathlib import Path


BANDWIDTH_WINDOW_MS = 10


def tensor_bandwidth(row):
    """Precompute sparse GB/s contributions so the viewer can filter individual tensors."""
    rates = defaultdict(float)
    window = BANDWIDTH_WINDOW_MS

    def add(rank, kind, size, start, stop):
        if not size:
            return
        first = int(start // window)
        # Spread the bytes uniformly over the observed span. A span shorter
        # than the timer resolution still contributes all bytes to one bin.
        rate = size / (window * 1e6)
        if stop <= (first + 1) * window:
            rates[rank, kind, first] += rate
            return
        for i in range(first, ceil(stop / window)):
            overlap = min(stop, (i + 1) * window) - max(start, i * window)
            rates[rank, kind, i] += rate * overlap / (stop - start)

    for _, size, start, stop, *_ in row['reads']:
        add(row['owner'], 'io', size, start, stop)
    for op in row['gpu']:
        # WaitSignal only observes a remote write. PutSignal carries the data.
        if op['kind'] != 'wait':
            add(op['rank'], op['kind'], op['size'], op['start'], op['stop'])
    return [[rank, kind, i, rate] for (rank, kind, i), rate in rates.items()]


# Wire values of ControlKind in pipeline/control.hpp.
CLAIM_REQUEST, CLAIM_RESPONSE, TRANSFER_REQUEST, MSN_REQUEST, MSN_GRANT = 1, 2, 3, 4, 5
TRANSFER_READY, TRANSFER_WRITTEN = 10, 11
MESSAGE_NAMES = {
    CLAIM_REQUEST: 'TENSOR_CLAIM_REQUEST', CLAIM_RESPONSE: 'TENSOR_CLAIM_RESPONSE',
    TRANSFER_READY: 'TRANSFER_READY', TRANSFER_WRITTEN: 'TRANSFER_WRITTEN',
    TRANSFER_REQUEST: 'TRANSFER_REQUEST', MSN_REQUEST: 'TRANSFER_MSN_REQUEST', MSN_GRANT: 'TRANSFER_MSN_GRANT',
}
MANAGER_SENDER = {CLAIM_RESPONSE: 'pool', MSN_GRANT: 'msn'}
MANAGER_RECEIVER = {CLAIM_REQUEST: 'pool', MSN_REQUEST: 'msn'}


def read_session(directory):
    files = sorted(Path(directory).glob('rank_*.json'))
    if not files:
        raise ValueError(f"No rank_*.json in {directory}. Pass the session directory.")
    ranks = [json.loads(path.read_text(encoding='utf-8')) for path in files]
    ranks.sort(key=lambda r: r['rank'])
    validate_session(ranks)
    return ranks


def validate_session(ranks):
    first = ranks[0]
    for rank in ranks:
        if rank['version'] not in (1, 2, 3):
            raise ValueError(f"Unsupported trace version {rank['version']}")
        if any(rank[key] != first[key] for key in ('version', 'session', 'world_size', 'tensors')):
            raise ValueError("Inconsistent session, world size or tensor metadata")
    if [r['rank'] for r in ranks] != list(range(first['world_size'])):
        raise ValueError(f"Expected one file per rank for a group of size {first['world_size']}")


def collect(directory):
    return join_ranks(read_session(directory))


def join_ranks(ranks):
    # Linux steady_clock and monotonic_ns share a timebase within a host.
    # Across hosts use the wall-clock sample from each rank, with no extra collective.
    multi_host = len({r['host'] for r in ranks}) > 1
    offsets = [r['clock'][1] - r['clock'][0] if multi_host else 0 for r in ranks]
    origin = min(r['clock'][0] + offset for r, offset in zip(ranks, offsets))
    rows = {}
    messages = {}

    def tensor(index):
        if index not in rows:
            name, size = ranks[0]['tensors'][index]
            rows[index] = dict(id=index, name=name, size=size, events=[], reads=[], gpu=[], messages=[])
            members = ranks[0].get('members', {}).get(str(index))
            if members:
                rows[index]['members'] = members
        return rows[index]

    # Each rank has one outstanding claim at a time. Its assignment order
    # matches both requests and responses, including in older traces.
    batches = []
    for record in ranks:
        rank_batches = []
        for kind, index, _, _, position, *_ in record['coordinator']:
            if kind == 'assigned':
                if position == 0:
                    rank_batches.append([])
                rank_batches[-1].append(index)
        batches.append(rank_batches)
    claim_order = {(kind, step): [iter(groups) for groups in batches]
                   for kind in (CLAIM_REQUEST, CLAIM_RESPONSE)
                   for step in ('route', 'dispatch', 'tx', 'rx')}

    def observe(rank, step, kind, index, source, receiver, timestamp, returned=None, destination=None):
        if kind in (CLAIM_REQUEST, CLAIM_RESPONSE):
            owner = source if kind == CLAIM_REQUEST else receiver
            # The final empty response and its request have no assigned tensors.
            for tensor_id in next(claim_order[kind, step][owner], ()):
                observe_tensor(rank, step, kind, tensor_id, source, receiver, timestamp, returned)
        elif kind in MESSAGE_NAMES and index >= 0:
            observe_tensor(rank, step, kind, index, source, receiver, timestamp, returned, destination)

    def observe_tensor(rank, step, kind, index, source, receiver, timestamp, returned, destination=None):
        # Grants forwarded by two children share a control recipient.
        # The data destination distinguishes the two hops.
        key = index, kind, source, receiver, destination
        if key not in messages:
            msg = dict(kind=MESSAGE_NAMES[kind], dst=receiver)
            if kind not in (CLAIM_REQUEST, CLAIM_RESPONSE):
                msg['transfer_src'] = source
                msg['transfer_dst'] = destination
            messages[key] = msg
            tensor(index)['messages'].append(msg)
        msg = messages[key]
        msg[step] = timestamp
        if step in ('route', 'tx'):
            msg['src'] = rank
            # From v3 the data receiver relays the grant to the sender,
            # even when the MSN manager and receiver share a rank.
            forwarded = kind == MSN_GRANT and receiver == source and ranks[0]['version'] >= 3
            msg['sender'] = rank if forwarded else MANAGER_SENDER.get(kind, rank)
            msg['receiver'] = MANAGER_RECEIVER.get(kind, receiver)
        if returned is not None:
            msg['returned'] = returned

    configs = []
    registrations = []
    for record, offset in zip(ranks, offsets):
        rank = record['rank']

        def ms(t):
            return round((t + offset - origin) / 1e6, 6)

        configs.append(dict(**record['config'], host=record['host'], start=ms(record['clock'][0]),
                            stop=ms(record['closed'])))
        for op in ('host_register', 'window_register'):
            for _, _, start, stop, offset_bytes, size, _ in record.get(op, ()):
                registrations.append((rank, op, offset_bytes, ms(start), ms(stop), size))
        for kind, index, timestamp, _, x, y, peer, *destination in record['coordinator']:
            if kind == 'assigned':
                row = tensor(index)
                row.update(owner=rank, assigned=ms(timestamp))
                # Older traces omit file metadata. Use the reading rank's local basename.
                if 'tensor_files' in record:
                    row['filename'] = record['filenames'][record['tensor_files'][index]]
            elif kind in ('route', 'dispatch'):
                observe(rank, kind, x, index, y, peer, ms(timestamp), destination=destination[0] if destination else None)
        for packet, peer, start, end in record['sent']:
            observe(rank, 'tx', *packet[:3], peer, ms(start), ms(end), packet[3] if record['version'] >= 2 else None)
        for packet, received in record['received']:
            observe(rank, 'rx', *packet[:3], rank, ms(received), destination=packet[3] if record['version'] >= 2 else None)

        workers = {}
        for kind, index, start, end, x, y, _ in record['io']:
            row = tensor(index)
            if kind == 'stage':
                row.update(stage=ms(start), offset=x, padded=y)
            elif kind == 'stage_free':
                row['events'].append([rank, 'stage', row['stage'], ms(start)])
            elif kind == 'read':
                row['reads'].append([x, y, ms(start), ms(end)])
            elif kind == 'worker':
                workers[index, x] = [ms(start), ms(end)]
        for kind, index, start, _, _, _, _ in record['io']:
            if kind != 'stage':
                continue
            row = tensor(index)
            if row['reads']:
                row['reads'].sort()
                for read in row['reads']:
                    read.extend(workers.get((index, read[0]), [None, None]))
                row['events'].append([rank, 'io', min(r[2] for r in row['reads']),
                                      max(r[3] for r in row['reads']), row['size']])

        allocated = {}
        transfers = {}
        for kind, index, timestamp, _, x, y, comm in record['device']:
            if kind == 'device':
                allocated[index] = ms(timestamp)
            elif kind == 'free':
                tensor(index)['events'].append([rank, 'device', allocated.pop(index), ms(timestamp)])
            elif kind in ('send', 'recv', 'put', 'wait'):
                transfers[x] = (kind, ms(timestamp), y, comm)
        for stream in ('copy', 'transfer'):
            for index, submit, enqueued, start, stop, observed, x, y in record[stream]:
                row = tensor(index)
                if stream == 'copy':
                    if not y:
                        continue
                    kind = 'd2d' if record['config']['backend'] in ('CUFILE', 'FGDS') else 'h2d'
                    info = dict(offset=x, size=y)
                else:
                    kind, queued, sequence, comm = transfers[y]
                    info = dict(peer=x, queued=queued, size=row['size'])
                    if kind in ('put', 'wait'):
                        info.update(peer_sequence=sequence)
                    else:
                        info.update(local=y, msn=sequence, comm=comm)
                row['gpu'].append(dict(rank=rank, kind=kind, submit=ms(submit), enqueued=ms(enqueued),
                                       start=ms(start), stop=ms(stop), observed=ms(observed), **info))
                row['events'].append([rank, kind, ms(start), ms(stop), info['size']])
        for index, start, resumed, released in record['users']:
            tensor(index)['events'].append([rank, 'user', ms(start), ms(released),
                                            ms(resumed) if resumed is not None else None])

    for row in rows.values():
        for msg in row['messages']:
            if msg['src'] == msg['dst']:
                msg.update(tx=msg['route'], rx=msg['dispatch'])
            row['events'].append([msg['sender'], 'tx', msg['tx'], msg['tx'], msg['kind']])
            row['events'].append([msg['receiver'], 'rx', msg['rx'], msg['rx'], msg['kind']])
        row['messages'].sort(key=lambda m: m['tx'])
        row['events'].sort(key=lambda e: e[2])
        row['gpu'].sort(key=lambda op: op['submit'])
        row['bandwidth'] = tensor_bandwidth(row)
        row['end'] = max(e[3] for e in row['events'])
    return dict(session=ranks[0]['session'], multiHost=multi_host, ranks=configs,
                bandwidthWindowMs=BANDWIDTH_WINDOW_MS, registrations=registrations,
                rows=sorted(rows.values(), key=lambda t: t['id']))
