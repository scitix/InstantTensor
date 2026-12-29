"""Assemble the offline viewer. Trace data stays in the selected file."""
from importlib.resources import files


def render():
    package = files('instanttensor.trace')
    template = package.joinpath('timeline.template').read_text(encoding='utf-8')
    for name in ('store', 'overview'):
        script = package.joinpath(name + '.js').read_text(encoding='utf-8')
        template = template.replace('__' + name.upper() + '__', script)
    return template
