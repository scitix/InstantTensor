"""Partition large rank logs by tensor ID before joining control and data events."""
from collections import defaultdict
import json
from pathlib import Path
import tempfile

from ._collect import CLAIM_REQUEST, CLAIM_RESPONSE, collect, join_ranks, validate_session

EVENTS = ('io', 'coordinator', 'device', 'copy', 'transfer', 'users', 'sent', 'received')
IN_MEMORY_LIMIT = 32 << 20


def rank_fields(stream):
    """Decode the outer object one array entry at a time using the JSON decoder."""
    decoder = json.JSONDecoder()
    text = ''
    pos = 0

    def refill():
        nonlocal text, pos
        chunk = stream.read(1 << 20)
        if not chunk:
            return False
        text = text[pos:] + chunk
        pos = 0
        return True

    def peek():
        nonlocal pos
        while True:
            if pos == len(text) and not refill():
                raise ValueError('Truncated rank JSON')
            if text[pos] not in ' \r\n\t':
                return text[pos]
            pos += 1

    def take(token):
        nonlocal pos
        if peek() != token:
            raise ValueError(f'Expected {token!r} in rank JSON')
        pos += 1

    def value():
        nonlocal pos
        peek()
        while True:
            try:
                item, end = decoder.raw_decode(text, pos)
            except json.JSONDecodeError:
                if not refill():
                    raise
                continue
            if end == len(text) and refill():
                continue
            pos = end
            return item

    take('{')
    while peek() != '}':
        key = value()
        take(':')
        if key in EVENTS:
            take('[')
            while peek() != ']':
                yield key, value()
                if peek() == ']':
                    break
                take(',')
            take(']')
        else:
            yield key, value()
        if peek() == '}':
            break
        take(',')
    take('}')
    if text[pos:].strip() or stream.read().strip():
        raise ValueError('Extra data after rank JSON')


def report_batches(directory, scratch, *, limit=IN_MEMORY_LIMIT, batch_size=None):
    paths = sorted(Path(directory).glob('rank_*.json'))
    if sum(path.stat().st_size for path in paths) <= limit:
        yield collect(directory)
        return

    # Keep session metadata and batch-level claims. Spill tensor-specific
    # records in bounded buffers, preserving order within each rank and channel.
    batch_size = batch_size or max(1, 4096 // len(paths))
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        ranks = []
        partitions = set()
        claims = defaultdict(list)
        assignments = defaultdict(list)
        for source, path in enumerate(paths):
            metadata = {}
            batches = defaultdict(bytearray)
            pending = 0

            def flush():
                for batch, block in batches.items():
                    with (Path(tmp) / str(batch)).open('ab') as out:
                        out.write(block)
                batches.clear()

            with path.open(encoding='utf-8') as stream:
                for key, event in rank_fields(stream):
                    if key not in EVENTS:
                        metadata[key] = event
                        continue
                    if key == 'coordinator':
                        step, index, _, _, kind, sender, peer = event[:7]
                        if step == 'assigned':
                            if kind == 0:
                                assignments[source].append(set())
                            group = assignments[source][-1]
                            if index // batch_size not in group:
                                event[4] = 0
                                group.add(index // batch_size)
                            kind = None
                        elif step not in ('route', 'dispatch'):
                            continue
                    elif key in ('sent', 'received'):
                        kind, index, sender, peer = event[0][:4]
                        step = 'tx' if key == 'sent' else 'rx'
                    else:
                        index = event[1] if key in ('io', 'device') else event[0]
                        kind = None
                    if kind in (CLAIM_REQUEST, CLAIM_RESPONSE):
                        owner = sender if kind == CLAIM_REQUEST else peer
                        claims[owner, kind, step].append((source, key, event))
                        continue
                    if index < 0:
                        continue
                    batch = index // batch_size
                    partitions.add(batch)
                    block = batches[batch]
                    line = json.dumps((source, key, event), separators=(',', ':')).encode()
                    block.extend(line)
                    block.append(10)
                    pending += len(line)
                    if pending >= 8 << 20:
                        flush()
                        pending = 0
                flush()
            ranks.append(metadata)
            if source and metadata['tensors'] == ranks[0]['tensors']:
                metadata['tensors'] = ranks[0]['tensors']

        by_rank = {record['rank']: i for i, record in enumerate(ranks)}
        validate_session(sorted(ranks, key=lambda r: r['rank']))
        # A claim spanning multiple partitions belongs to each of them. Rebase
        # the first assignment in each partition so the normal join sees one
        # request/response for that partial batch.
        claim_records = defaultdict(list)
        for (owner, _, _), records in claims.items():
            for destinations, item in zip(assignments[by_rank[owner]], records):
                for batch in destinations:
                    claim_records[batch].append(item)
        for batch in sorted(partitions or {0}):
            records = [dict(r, **{k: [] for k in EVENTS}) for r in ranks]
            for source, key, event in claim_records.pop(batch, []):
                records[source][key].append(event)
            if partitions:
                with (Path(tmp) / str(batch)).open('rb') as stream:
                    for line in stream:
                        source, key, event = json.loads(line)
                        records[source][key].append(event)
            yield join_ranks(sorted(records, key=lambda r: r['rank']))
