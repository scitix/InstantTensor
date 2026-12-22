"""Produce a self-contained HTML file, even for untrusted tensor names."""
from importlib.resources import files
import json


def render(report):
    template = files('instanttensor.trace').joinpath('timeline.template').read_text(encoding='utf-8')
    payload = json.dumps(report, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    return template.replace('__REPORT__', payload)
