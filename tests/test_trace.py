import json
import sys

import pytest
import torch

from instanttensor import Backend, safe_open
from instanttensor.trace.__main__ import main
from instanttensor.trace._collect import collect
from instanttensor.trace._render import render


def empty_record(rank, world=1):
    return dict(version=1, session='session', rank=rank, world_size=world, host='host',
                clock=[100, 200], closed=4000, config={}, tensors=[], io=[], device=[],
                coordinator=[], transfer=[], copy=[], sent=[], received=[], users=[])


def test_cli_empty_session(tmp_path, monkeypatch):
    (tmp_path / 'rank_0.json').write_text(json.dumps(empty_record(0)))
    monkeypatch.setattr(sys, 'argv', ['instanttensor.trace', str(tmp_path)])
    main()
    html = (tmp_path / 'timeline.html').read_text(encoding='utf-8')
    assert '__REPORT__' not in html
    assert '"rows":[]' in html


def test_reject_incomplete_or_mixed_session(tmp_path):
    (tmp_path / 'rank_0.json').write_text(json.dumps(empty_record(0, 2)))
    with pytest.raises(ValueError, match='one file per rank'):
        collect(tmp_path)
    other = empty_record(1, 2)
    other['session'] = 'other'
    (tmp_path / 'rank_1.json').write_text(json.dumps(other))
    with pytest.raises(ValueError, match='Inconsistent session'):
        collect(tmp_path)


def test_render_escapes_tensor_names():
    name = '</script><script>alert("unsafe")</script>'
    html = render({'name': name})
    assert name not in html
    assert r'\u003c/script>' in html


def test_join_gloo_and_local_control(tmp_path):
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
    assert remote['src'] == 0 and remote['dst'] == 1
    assert remote['route'] < remote['tx'] < remote['rx'] < remote['dispatch']
    assert local['src'] == local['dst'] == 1
    assert local['route'] == local['tx'] < local['rx'] == local['dispatch']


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
        report = collect(directory)
        row, = report['rows']
        assert row['name'] == name and row['size'] == values.nbytes
        assert len(row['reads']) == 5
        assert all(submit <= start <= finish <= done for _, _, submit, done, start, finish in row['reads'])
        assert row['gpu'][0]['kind'] == 'h2d'
        assert row['gpu'][0]['stop'] >= row['gpu'][0]['start']
        assert {e[1] for e in row['events']} == {'stage', 'io', 'h2d', 'ready', 'device', 'user'}
        usage, = [e for e in row['events'] if e[1] == 'user']
        assert usage[2] <= usage[3] and (usage[4] is None) == early
    assert len(list(root.glob('*/rank_0.json'))) == 2
