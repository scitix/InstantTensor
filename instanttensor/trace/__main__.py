import argparse
from pathlib import Path

from ._archive import write_archive
from ._batches import report_batches
from ._render import render


def main():
    parser = argparse.ArgumentParser(description="Pack a trace session and write its offline viewer.")
    parser.add_argument("session", type=Path, help="Directory containing the rank_*.json files")
    parser.add_argument("-o", "--output", type=Path, help="Output .ittrace file (default: SESSION/trace.ittrace)")
    args = parser.parse_args()
    output = args.output or args.session / 'trace.ittrace'
    viewer = output.with_name('viewer.html')
    if output.suffix.lower() == '.html':
        viewer, output = output, output.with_suffix('.ittrace')
    elif output.suffix.lower() != '.ittrace':
        parser.error('Use an .ittrace or .html output path')
    try:
        write_archive(output, report_batches(args.session, output.parent))
        viewer.write_text(render(), encoding='utf-8')
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        parser.error(f"Cannot render {args.session}: {error}")
    print(output)
    print(viewer)


if __name__ == '__main__':
    main()
