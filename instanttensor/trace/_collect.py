"""Join rank-local records by tensor ID and transfer hop, without importing the loader."""
import json
from pathlib import Path


# Wire values of ControlKind in loader.hpp.
TRANSFER_MESSAGES = {3: 'TRANSFER_REQUEST', 4: 'TRANSFER_MSN_REQUEST', 5: 'TRANSFER_MSN_GRANT'}


def read_session(directory):
    files = sorted(Path(directory).glob('rank_*.json'))
    if not files:
        raise ValueError(f"No rank_*.json in {directory}. Pass the session directory.")
    ranks = [json.loads(path.read_text(encoding='utf-8')) for path in files]
    ranks.sort(key=lambda r: r['rank'])
    first = ranks[0]
    for rank in ranks:
        if rank['version'] != 1:
            raise ValueError(f"Unsupported trace version {rank['version']}")
        if any(rank[key] != first[key] for key in ('session', 'world_size', 'tensors')):
            raise ValueError("Inconsistent session, world size or tensor metadata")
    if [r['rank'] for r in ranks] != list(range(first['world_size'])):
        raise ValueError(f"Expected one file per rank for a group of size {first['world_size']}")
    return ranks


def collect(directory):
    ranks = read_session(directory)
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
        return rows[index]

    def message(index, kind, source, receiver):
        # Each rank forwards a particular tensor at most once. Both grants
        # for a hop have the same source, but different control recipients.
        key = index, kind, source, receiver
        if key not in messages:
            messages[key] = dict(kind=TRANSFER_MESSAGES[kind], dst=receiver)
            tensor(index)['messages'].append(messages[key])
        return messages[key]

    configs = []
    for record, offset in zip(ranks, offsets):
        rank = record['rank']

        def ms(t):
            return round((t + offset - origin) / 1e6, 6)

        configs.append(dict(**record['config'], host=record['host'], start=ms(record['clock'][0]),
                            stop=ms(record['closed'])))
        for kind, index, timestamp, _, x, y, peer in record['coordinator']:
            if kind == 'assigned':
                tensor(index).update(owner=rank, assigned=ms(timestamp))
            elif kind == 'route':
                message(index, x, y, peer).update(src=rank, route=ms(timestamp))
            elif kind == 'dispatch':
                message(index, x, y, peer)['dispatch'] = ms(timestamp)
        for packet, peer, start, end in record['sent']:
            kind, index, source = packet[:3]
            if kind in TRANSFER_MESSAGES:
                message(index, kind, source, peer).update(tx=ms(start), returned=ms(end))
        for packet, received in record['received']:
            kind, index, source = packet[:3]
            if kind in TRANSFER_MESSAGES:
                message(index, kind, source, rank)['rx'] = ms(received)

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
                                      max(r[3] for r in row['reads'])])

        allocated = {}
        transfers = {}
        for kind, index, timestamp, _, x, y, _ in record['device']:
            row = tensor(index)
            if kind == 'device':
                allocated[index] = ms(timestamp)
            elif kind == 'free':
                row['events'].append([rank, 'device', allocated.pop(index), ms(timestamp)])
            elif kind == 'ready':
                row['events'].append([rank, 'ready', ms(timestamp), ms(timestamp)])
            elif kind in ('send', 'recv'):
                transfers[x] = (kind, ms(timestamp), y)
        for stream in ('copy', 'transfer'):
            for index, submit, enqueued, start, stop, observed, x, y in record[stream]:
                row = tensor(index)
                if stream == 'copy':
                    if not y:
                        continue
                    kind = 'd2d' if record['config']['backend'] in ('CUFILE', 'FGDS') else 'h2d'
                    info = dict(offset=x, size=y)
                else:
                    kind, queued, msn = transfers[y]
                    info = dict(peer=x, local=y, msn=msn, queued=queued, size=row['size'])
                row['gpu'].append(dict(rank=rank, kind=kind, submit=ms(submit), enqueued=ms(enqueued),
                                       start=ms(start), stop=ms(stop), observed=ms(observed), **info))
                row['events'].append([rank, kind, ms(start), ms(stop)])
        for index, start, resumed, released in record['users']:
            tensor(index)['events'].append([rank, 'user', ms(start), ms(released),
                                            ms(resumed) if resumed is not None else None])

    for row in rows.values():
        for msg in row['messages']:
            if msg['src'] == msg['dst']:
                msg.update(tx=msg['route'], rx=msg['dispatch'])
            row['events'].append([msg['src'], 'tx', msg['tx'], msg['tx'], msg['kind']])
            row['events'].append([msg['dst'], 'rx', msg['rx'], msg['rx'], msg['kind']])
        row['messages'].sort(key=lambda m: m['tx'])
        row['events'].sort(key=lambda e: e[2])
        row['gpu'].sort(key=lambda op: op['submit'])
        row['end'] = max(e[3] for e in row['events'])
    return dict(session=ranks[0]['session'], multiHost=multi_host, ranks=configs,
                rows=sorted(rows.values(), key=lambda t: t['id']))
