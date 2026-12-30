"""Indexed trace archive. Offsets are absolute, and every block is an independent gzip stream."""
import gzip
import json
import os
import struct
import sys
import tempfile
from array import array
from collections import defaultdict
from pathlib import Path

PREFIX = struct.Struct('<8sIQQ')
MAGIC = b'ITTRACE\0'
VERSION = 1
BLOCK_BYTES = 1 << 20
BATCH_ROWS = 64


def encode(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False).encode()


class ArchiveWriter:
    def __init__(self, stream, metadata):
        self.stream = stream
        stream.write(bytes(PREFIX.size))
        self.header = dict(metadata, totalBytes=0, transfers=0, count=0, missingClaims=False,
                           lanes={}, kinds=[], index=[], pages=[], details=[])
        self.buffers = defaultdict(lambda: array('d'))
        self.names = {}
        self.index = []
        self.pages = []
        self.details = []
        self.batch_bytes = 0
        # Registration is rank-wide. Emit it once, independent of tensor partitions.
        for registration in self.header.pop('registrations', ()):
            self.append(*registration)

    def block(self, raw):
        start = self.stream.tell()
        self.stream.write(gzip.compress(raw, compresslevel=4, mtime=0))
        return [start, self.stream.tell() - start, len(raw)]

    def flush_lane(self, key):
        values = self.buffers.pop(key)
        if sys.byteorder != 'little':
            values.byteswap()
        self.header['lanes'].setdefault(key, []).append(self.block(values.tobytes()))

    def append(self, rank, op, index, start, stop, value):
        # Four little-endian doubles per entry, directly readable as a Float64Array.
        key = f'{rank}:{op}'
        lane = self.buffers[key]
        lane.extend((index, start, stop, value))
        if len(lane) * lane.itemsize >= BLOCK_BYTES:
            self.flush_lane(key)

    def add(self, row):
        header = self.header
        index = header['count']
        header['totalBytes'] += row['size']
        header['transfers'] += sum(op['kind'] in ('send', 'put') for op in row['gpu'])
        if row.get('owner') == 0 and not any(m.get('sender') == 'pool' for m in row['messages']):
            header['missingClaims'] = True
        for rank, op, start, stop, *info in row['events']:
            value = info[0] if info else None
            if op in ('tx', 'rx'):
                # Signed, one-based message kind encodes TX (positive) and RX (negative).
                value = self.names.setdefault(value, len(self.names) + 1) * (1 if op == 'tx' else -1)
                op = 'control'
            self.append(rank, op, index, start, stop, value if value is not None else -1)
        for _, _, start, stop, *_ in row['reads']:
            self.append(row['owner'], 'chunks', index, start, stop, 0)
        for rank, op, window, rate in row['bandwidth']:
            self.append(rank, op + '-bw', index, window, window + 1, rate)

        msn = next((op['msn'] for op in row['gpu'] if 'msn' in op), None)
        self.index.append([row['id'], row['name'], row.get('owner'), row['size'], row.get('stage'),
                           row.get('padded'), row['events'][0][2], row['end'], msn])
        if 'members' in row:
            self.index[-1].append([name for _, name, _ in row['members'][1:]])
        links = [[m['sender'], m['receiver'], m['tx'], m['rx']] for m in row['messages']]
        page = encode([row['events'], links])
        detail = encode({k: v for k, v in row.items() if k not in ('events', 'bandwidth', 'name')})
        self.pages.append(page)
        self.details.append(detail)
        header['count'] += 1
        self.batch_bytes += len(page) + len(detail)
        if self.batch_bytes >= BLOCK_BYTES or len(self.pages) >= BATCH_ROWS:
            self.flush_rows()

    def flush_rows(self):
        if not self.pages:
            return
        for name, rows in [('pages', self.pages), ('details', self.details)]:
            first = self.header['count'] - len(rows)
            self.header[name].append([first, *self.block(b'[' + b','.join(rows) + b']')])
            rows.clear()
        self.batch_bytes = 0
        if len(self.index) >= 4096:
            self.flush_index()

    def flush_index(self):
        if self.index:
            self.header['index'].append(self.block(encode(self.index)))
            self.index.clear()

    def finish(self):
        self.flush_rows()
        self.flush_index()
        for key in list(self.buffers):
            self.flush_lane(key)
        self.header['kinds'] = list(self.names)
        offset, length, _ = self.block(encode(self.header))
        self.stream.seek(0)
        self.stream.write(PREFIX.pack(MAGIC, VERSION, offset, length))


def write_archive(output, reports):
    """Write batches from one session without constructing a full JSON report."""
    output = Path(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        tmp = Path(directory) / 'archive'
        with tmp.open('wb') as stream:
            writer = None
            for report in reports:
                if writer is None:
                    writer = ArchiveWriter(stream, {k: v for k, v in report.items() if k != 'rows'})
                for row in report['rows']:
                    writer.add(row)
            if writer is None:
                raise ValueError('Missing trace session')
            writer.finish()
        os.replace(tmp, output)
