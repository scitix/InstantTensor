import gzip
import json
import os
import struct
import sys

import pytest
import torch

from instanttensor import Backend, safe_open
from instanttensor._internal import constants
from instanttensor.trace.__main__ import main
from instanttensor.trace._archive import MAGIC, PREFIX, VERSION, write_archive
from instanttensor.trace._batches import report_batches
from instanttensor.trace._collect import collect
from instanttensor.trace._render import render


def empty_record(rank, world=1):
    return dict(version=1, session='session', rank=rank, world_size=world, host='host',
                clock=[100, 200], closed=4000, config={}, tensors=[], io=[], device=[],
                coordinator=[], transfer=[], copy=[], sent=[], received=[], users=[])


def unpack(archive):
    raw = archive.read_bytes()
    magic, version, offset, length = PREFIX.unpack_from(raw)
    assert (magic, version) == (MAGIC, VERSION)
    assert offset + length == len(raw)
    return json.loads(gzip.decompress(raw[offset:])), raw


def test_cli_empty_session(tmp_path, monkeypatch):
    (tmp_path / 'rank_0.json').write_text(json.dumps(empty_record(0)))
    monkeypatch.setattr(sys, 'argv', ['instanttensor.trace', str(tmp_path)])
    main()
    assert (tmp_path / 'viewer.html').read_text(encoding='utf-8') == render()
    header, _ = unpack(tmp_path / 'trace.ittrace')
    assert header['count'] == 0 and header['pages'] == []


def test_reject_incomplete_or_mixed_session(tmp_path):
    (tmp_path / 'rank_0.json').write_text(json.dumps(empty_record(0, 2)))
    with pytest.raises(ValueError, match='one file per rank'):
        collect(tmp_path)
    other = empty_record(1, 2)
    other['session'] = 'other'
    (tmp_path / 'rank_1.json').write_text(json.dumps(other))
    with pytest.raises(ValueError, match='Inconsistent session'):
        collect(tmp_path)


def test_archive_random_access(tmp_path):
    name = '</script><script>alert("unsafe")</script>'
    record = empty_record(0)
    for i in range(130):
        record['tensors'].append([name + str(i), 16])
        record['coordinator'].append(['assigned', i, 150, 0, i, 0, 0])
        record['users'].append([i, 200+i, 300+i, 310+i])
    (tmp_path / 'rank_0.json').write_text(json.dumps(record))
    output = tmp_path / 'model.ittrace'
    write_archive(output, report_batches(tmp_path, tmp_path, limit=0, batch_size=25))
    header, raw = unpack(output)
    assert name not in render()
    assert header['count'] == 130
    assert [b[0] for b in header['details']] == [0, 64, 128]

    def read(offset, length, size):
        block = gzip.decompress(raw[offset:offset + length])
        assert len(block) == size
        return json.loads(block)

    assert read(*header['index'][0])[129][1] == name + '129'
    assert read(*header['details'][-1][1:])[1]['id'] == 129
    assert read(*header['pages'][-1][1:])[1][0] == collect(tmp_path)['rows'][129]['events']


def test_fused_members_in_partitioned_archive(tmp_path):
    members = [[0, 'first', 16], [1, 'second', 32]]
    for rank in range(2):
        record = empty_record(rank, 2)
        record['tensors'] = [['first (fused ×2)', 48]]
        if rank == 0:
            record['members'] = {0: members}
        else:
            record['users'] = [[0, 300, 310, 320]]
        (tmp_path / f'rank_{rank}.json').write_text(json.dumps(record))
    output = tmp_path / 'model.ittrace'
    write_archive(output, report_batches(tmp_path, tmp_path, limit=0))
    header, raw = unpack(output)
    assert header['count'] == 1
    offset, length, _ = header['index'][0]
    assert json.loads(gzip.decompress(raw[offset:offset + length]))[0][-1] == ['second']
    _, offset, length, _ = header['details'][0]
    assert json.loads(gzip.decompress(raw[offset:offset + length]))[0]['members'] == members


def test_registration_lanes_are_not_tensor_events(tmp_path):
    record = empty_record(0)
    record['tensors'] = [['a', 16], ['b', 16]]
    # A legacy ready marker must not produce a lane.
    record['device'] = [['ready', i, 300 + i, 0, 0, 0, 0] for i in (0, 1)]
    record['users'] = [[i, 320 + i, 330 + i, 340 + i] for i in (0, 1)]
    record['window_register'] = [['window_register', -1, 120, 180, 0, 4096, 0]]
    record['host_register'] = [['host_register', -1, 180, 220, 65536, 8192, 0]]
    (tmp_path / 'rank_0.json').write_text(json.dumps(record))
    output = tmp_path / 'trace.ittrace'
    write_archive(output, report_batches(tmp_path, tmp_path, limit=0, batch_size=1))
    header, raw = unpack(output)
    assert header['count'] == 2
    assert '0:ready' not in header['lanes']
    for op, expected in [('window_register', (0, 0.00002, 0.00008, 4096)),
                         ('host_register', (65536, 0.00008, 0.00012, 8192))]:
        (offset, length, _), = header['lanes']['0:' + op]
        assert struct.unpack('<4d', gzip.decompress(raw[offset:offset + length])) == expected


def test_bandwidth_windows(tmp_path):
    a, b = (empty_record(i, 2) for i in range(2))
    for record in (a, b):
        record.update(clock=[0, 0], closed=35_000_000, tensors=[['weight', 20_000_000]])
    a['config']['backend'] = 'MMAP'
    a['coordinator'] = [['assigned', 0, 0, 0, 0, 0, 0]]
    a['io'] = [
        ['stage', 0, 0, 0, 0, 20_000_000, 0],
        ['read', 0, 5_000_000, 25_000_000, 0, 16_000_000, 0],
        ['read', 0, 8_000_000, 10_000_000, 16_000_000, 4_000_000, 0],
    ]
    a['copy'] = [
        [0, 0, 0, 25_000_000, 30_000_000, 0, 0, 16_000_000],
        [0, 0, 0, 30_000_000, 30_000_000, 0, 16_000_000, 4_000_000],
    ]
    for record, kind in ((a, 'send'), (b, 'recv')):
        record['device'] = [[kind, 0, 0, 0, 0, 0, 0]]
        record['transfer'] = [[0, 0, 0, 31_000_000, 34_000_000, 0, 1-record['rank'], 0]]
        (tmp_path / f"rank_{record['rank']}.json").write_text(json.dumps(record))
    report = collect(tmp_path)
    assert report['bandwidthWindowMs'] == 10
    row, = report['rows']
    assert row['bandwidth'] == [
        [0, 'io', 0, 0.8], [0, 'io', 1, 0.8], [0, 'io', 2, 0.4],
        [0, 'h2d', 2, 1.6], [0, 'h2d', 3, 0.4],
        [0, 'send', 3, 2.0], [1, 'recv', 3, 2.0],
    ]
    assert [e[4] for e in row['events']] == [20_000_000, 16_000_000, 4_000_000, 20_000_000, 20_000_000]


def test_join_remote_and_local_control(tmp_path):
    a, b = (empty_record(i, 2) for i in range(2))
    a['tensors'] = b['tensors'] = [['weight', 16]]
    a['coordinator'] = [['assigned', 0, 101, 0, 0, 0, 0], ['route', 0, 200, 0, 3, 0, 1]]
    b['coordinator'] = [['dispatch', 0, 260, 0, 3, 0, 1], ['route', 0, 270, 0, 4, 0, 1],
                        ['dispatch', 0, 280, 0, 4, 0, 1]]
    packet = [3, 0, 0, 1, 0, 0, 0, 0, 0]
    a['sent'] = [[packet, 1, 210, 220]]
    b['received'] = [[packet, 250]]
    for r in (a, b):
        (tmp_path / f"rank_{r['rank']}.json").write_text(json.dumps(r))
    remote, local = collect(tmp_path)['rows'][0]['messages']
    # Both requests belong to the same hop even though their control senders differ.
    assert remote['transfer_src'] == local['transfer_src'] == 0
    assert (remote['sender'], remote['receiver']) == (0, 1)
    assert remote['src'] == 0 and remote['dst'] == 1
    assert remote['route'] < remote['tx'] < remote['rx'] < remote['dispatch']
    assert (local['sender'], local['receiver']) == (1, 'msn')
    assert local['src'] == local['dst'] == 1
    assert local['route'] == local['tx'] < local['rx'] == local['dispatch']


def test_two_grants_to_same_sender_keep_distinct_data_destinations(tmp_path):
    sender, _, manager = records = [empty_record(i, 3) for i in range(3)]
    for rank in records:
        rank.update(version=2, tensors=[['weight', 16]])
    for peer in (1, 2):
        start = 100 * peer
        grant = [5, 0, 0, peer, 0, 0, peer - 1, 0, peer - 1]
        manager['coordinator'].append(['route', 0, start, 0, 5, 0, 0, peer])
        manager['sent'].append([grant, 0, start + 10, start + 20])
        sender['received'].append([grant, start + 30])
        sender['coordinator'].append(['dispatch', 0, start + 40, 0, 5, 0, 0, peer])
    for record in records:
        (tmp_path / f"rank_{record['rank']}.json").write_text(json.dumps(record))
    grants = collect(tmp_path)['rows'][0]['messages']
    assert [(m['dst'], m['transfer_src'], m['transfer_dst']) for m in grants] == [(0, 0, 1), (0, 0, 2)]


def test_control_roles_and_claim_order(tmp_path):
    pool, worker, msn = records = [empty_record(i, 3) for i in range(3)]
    for record in records:
        record['tensors'] = [['a', 16], ['b', 16]]

    # Older traces only recorded remote claims in the Gloo logs. Requests all
    # have a placeholder ID of zero, including the final unsuccessful claim.
    for i, index in enumerate((1, 0, -1)):
        start = 200 + 100 * i
        request = [1, 0, 1, 0, 0, 0, 0, 0, 0]
        response = [2, index, 0, 1, 0, 0, 0, 0, 0]
        worker['sent'].append([request, 0, start, start + 10])
        pool['received'].append([request, start + 20])
        pool['sent'].append([response, 1, start + 30, start + 40])
        worker['received'].append([response, start + 50])
        if index >= 0:
            worker['coordinator'].append(['assigned', index, start + 60, 0, 0, 0, 0])

    grant = [5, 1, 1, 2, 0, 0, 0, 0, 0]
    msn['coordinator'] = [['route', 1, 500, 0, 5, 1, 1]]
    msn['sent'] = [[grant, 1, 510, 520]]
    worker['received'].append([grant, 530])
    worker['coordinator'].append(['dispatch', 1, 540, 0, 5, 1, 1])
    for record in records:
        (tmp_path / f"rank_{record['rank']}.json").write_text(json.dumps(record))

    second, first = collect(tmp_path)['rows']
    assert 'filename' not in first  # Older sessions have no file metadata.
    request, response, grant = first['messages']
    assert len(second['messages']) == 2
    assert request['tx'] == 0.0001 and second['messages'][0]['tx'] == 0.0002
    assert (request['sender'], request['receiver']) == (1, 'pool')
    assert (response['sender'], response['receiver']) == ('pool', 1)
    assert (grant['sender'], grant['receiver'], grant['src']) == ('msn', 1, 2)
    assert [(e[0], e[1]) for e in first['events']] == [
        (1, 'tx'), ('pool', 'rx'), ('pool', 'tx'), (1, 'rx'), ('msn', 'tx'), (1, 'rx')]


@pytest.mark.parametrize('inline_first_id', [False, True], ids=['payload', 'legacy-inline'])
def test_batched_claim_trace(tmp_path, inline_first_id):
    pool, worker = [empty_record(i, 2) for i in range(2)]
    for record in (pool, worker):
        record['tensors'] = [['a', 16], ['b', 16], ['c', 16]]
    for start, ids in ((200, [2, 0]), (300, [1]), (400, [])):
        request = [1, 0, 1, 0, 8192, 0, 0, 0, 0]
        response = [2, ids[0] if inline_first_id and ids else -1, 0, 1, len(ids), 0, 0, 0, 0]
        worker['sent'].append([request, 0, start, start + 10])
        pool['received'].append([request, start + 20])
        pool['sent'].append([response, 1, start + 30, start + 40])
        worker['received'].append([response, start + 50])
        for position, index in enumerate(ids):
            worker['coordinator'].append(['assigned', index, start + 60, 0, position, 0, 0])
    for record in (pool, worker):
        (tmp_path / f"rank_{record['rank']}.json").write_text(json.dumps(record))

    a, b, c = collect(tmp_path)['rows']
    batches = report_batches(tmp_path, tmp_path, limit=0, batch_size=1)
    assert [row for batch in batches for row in batch['rows']] == [a, b, c]
    assert a['messages'] == c['messages']
    request, response = a['messages']
    assert request['tx'] == 0.0001 and response['rx'] == 0.00015
    assert len(b['messages']) == 2 and b['messages'][0]['tx'] == 0.0002
    assert b['messages'][1]['rx'] == 0.00025


def test_one_sided_transfer_trace(tmp_path):
    sender, receiver = (empty_record(i, 2) for i in range(2))
    for record in (sender, receiver):
        record['config']['transfer_backend'] = 'NCCL_ONE_SIDED'
        record['tensors'] = [['weight', 32]]
    sender['device'] = [['put', 0, 200, 0, 7, 2, 0]]
    sender['transfer'] = [[0, 210, 220, 230, 240, 250, 1, 7]]
    receiver['device'] = [['wait', 0, 300, 0, 5, 2, 0]]
    receiver['transfer'] = [[0, 310, 320, 330, 340, 350, 0, 5]]
    for kind, src, dst, stamp in [(3, sender, receiver, 110), (10, receiver, sender, 160),
                                   (11, sender, receiver, 260)]:
        packet = [kind, 0, 0, 1, 0, 0, 2 if kind == 11 else 0, 512 if kind == 10 else 0, 0]
        src['sent'].append([packet, dst['rank'], stamp, stamp + 1])
        dst['received'].append([packet, stamp + 2])
    for record in (sender, receiver):
        (tmp_path / f"rank_{record['rank']}.json").write_text(json.dumps(record))
    row, = collect(tmp_path)['rows']
    request, ready, written = row['messages']
    assert [m['kind'] for m in row['messages']] == ['TRANSFER_REQUEST', 'TRANSFER_READY', 'TRANSFER_WRITTEN']
    assert [(m['sender'], m['receiver']) for m in row['messages']] == [(0, 1), (1, 0), (0, 1)]
    assert request['transfer_src'] == ready['transfer_src'] == written['transfer_src'] == 0
    put, wait = row['gpu']
    assert (put['kind'], wait['kind']) == ('put', 'wait')
    assert row['bandwidth'] == [[0, 'put', 0, 32 / 10_000_000]]
    assert put['peer_sequence'] == wait['peer_sequence'] == 2
    assert 'msn' not in put and 'msn' not in wait
    assert ready['rx'] < put['queued'] < put['observed'] < written['tx'] < written['rx'] < wait['queued']


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_trace_on_open_and_early_close(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    path = str(tmp_path / 'data.safetensors')
    root = tmp_path / 'traces'
    name = 'weight.<0>'
    values = torch.arange(4096, dtype=torch.int32)
    save_file({name: values}, path)
    monkeypatch.delenv('INSTANTTENSOR_TRACE_DIR', raising=False)
    with safe_open(path, 'pt', 0, backend=Backend.MMAP) as loader:
        assert loader.trace is None
        assert next(loader.tensors())[0] == name
    assert not root.exists()

    monkeypatch.setenv('INSTANTTENSOR_TRACE_DIR', str(root))
    for early in (False, True):
        loader = safe_open(path, 'pt', 0, load_now=False, copy=not early, backend=Backend.MMAP,
                           chunk_size=4096, io_depth=2)
        assert len(list(root.glob('*'))) == int(early)
        with loader:
            for key, value in loader.tensors():
                assert key == name and torch.equal(value.cpu(), values)
                if early:
                    break
        directory = root / loader.trace.session
        record = json.loads((directory / 'rank_0.json').read_text())
        assert record['sent'] == record['received'] == []
        assert all(event[0] != 'ready' for event in record['device'])
        response_ids = [index for kind, index, _, _, op, *_ in record['coordinator']
                        if kind == 'route' and op == 2]
        assert response_ids == [-1, -1]  # One assignment and the final empty response.
        report = collect(directory)
        assert report['ranks'][0]['page_size'] == os.sysconf('SC_PAGE_SIZE')
        assert report['ranks'][0]['tensor_alignment'] == constants.MAX_TENSOR_ALIGNMENT
        row, = report['rows']
        assert row['name'] == name and row['size'] == values.nbytes
        assert len(row['reads']) == 5
        assert all(submit <= start <= finish <= done for _, _, submit, done, start, finish in row['reads'])
        assert row['gpu'][0]['kind'] == 'h2d'
        assert row['gpu'][0]['stop'] >= row['gpu'][0]['start']
        assert {e[1] for e in row['events']} == {'stage', 'io', 'h2d', 'device', 'user', 'tx', 'rx'}
        request, response = row['messages']
        assert (request['sender'], request['receiver']) == (0, 'pool')
        assert (response['sender'], response['receiver']) == ('pool', 0)
        assert request['tx'] <= request['rx'] <= response['tx'] <= response['rx'] <= row['assigned']
        usage, = [e for e in row['events'] if e[1] == 'user']
        assert usage[2] <= usage[3] and (usage[4] is None) == early
    assert len(list(root.glob('*/rank_0.json'))) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_staging_waits_for_first_read_slot(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    page = os.sysconf('SC_PAGE_SIZE')
    path = str(tmp_path / 'weights.safetensors')
    tensors = {f't{i}': torch.full((4 * page,), i, dtype=torch.uint8) for i in range(3)}
    save_file(tensors, path)
    monkeypatch.setenv('INSTANTTENSOR_TRACE_DIR', str(tmp_path))
    # Keep each tensor separate while allowing the whole batch in staging.
    with safe_open(path, 'pt', 0, backend=Backend.MMAP, chunk_size=page, io_depth=1,
                   staging_buffer_size=16 * page, device_buffer_size=8 * page + 16) as loader:
        for name, tensor in loader.tensors():
            assert torch.equal(tensor.cpu(), tensors[name])

    rows = sorted(collect(tmp_path / loader.trace.session)['rows'], key=lambda row: row['stage'])
    assert len(rows) == len(tensors)
    for previous, current in zip(rows, rows[1:]):
        assert max(read[3] for read in previous['reads']) <= current['stage']


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_multifile_trace_filenames(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    paths = [tmp_path / 'b.safetensors', tmp_path / 'a&1.safetensors']
    for i, path in enumerate(paths):
        save_file({f'weight{i}': torch.arange(32)}, str(path))
    monkeypatch.setenv('INSTANTTENSOR_TRACE_DIR', str(tmp_path))
    with safe_open([str(path) for path in paths], 'pt', 0, backend=Backend.MMAP) as loader:
        for _ in loader.tensors():
            pass
    directory = tmp_path / loader.trace.session
    record = json.loads((directory / 'rank_0.json').read_text())
    assert record['filenames'] == sorted(path.name for path in paths)
    rows = collect(directory)['rows']
    assert {row['name']: row['filename'] for row in rows} == {
        f'weight{i}': path.name for i, path in enumerate(paths)}


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('on_open', ['0', '1'])
def test_h2d_registration_boundary(tmp_path, monkeypatch, on_open):
    from safetensors.torch import save_file

    registration_size = constants.CUDA_HOST_REGISTRATION_CHUNK_SIZE
    values = torch.arange(2 * registration_size, dtype=torch.uint8)
    path = tmp_path / 'boundary.safetensors'
    save_file({'weight': values}, str(path))
    prefix = (path.stat().st_size - values.nbytes) % os.sysconf('SC_PAGE_SIZE')
    assert prefix
    monkeypatch.setenv('INSTANTTENSOR_EXP_HOST_REGISTER_ON_OPEN', on_open)
    monkeypatch.setenv('INSTANTTENSOR_TRACE_DIR', str(tmp_path))
    # A cached pool must still split at the original registration boundary.
    for cache in ('1', '0'):
        monkeypatch.setenv('INSTANTTENSOR_CACHE_BUFFER', cache)
        with safe_open(str(path), 'pt', 0, backend=Backend.MMAP, copy=False, io_depth=4,
                       staging_buffer_size=values.nbytes + os.sysconf('SC_PAGE_SIZE'),
                       device_buffer_size=3 * values.nbytes) as loader:
            for _, tensor in loader.tensors():
                assert torch.equal(tensor.cpu(), values)
        report = collect(tmp_path / loader.trace.session)
        row, = report['rows']
        calls = report['registrations']
        if cache == '1':
            assert [(rank, op, offset, size) for rank, op, offset, _, _, size in calls] == [
                (0, 'host_register', 0, registration_size),
                (0, 'host_register', registration_size, registration_size),
                (0, 'host_register', 2 * registration_size, os.sysconf('SC_PAGE_SIZE'))]
            assert all(0 <= start <= stop for _, _, _, start, stop, _ in calls)
            if on_open == '1':
                assert calls[-1][4] <= row['stage']
            else:
                assert max(read[3] for read in row['reads']) <= calls[0][3]
                assert calls[0][4] <= row['gpu'][0]['submit'] < calls[1][3]
        else:
            assert not calls
        offset = 0
        for copy in row['gpu']:
            assert copy['kind'] == 'h2d' and copy['offset'] == offset
            start = prefix + offset
            assert start // registration_size == (start + copy['size'] - 1) // registration_size
            offset += copy['size']
        assert offset == values.nbytes
