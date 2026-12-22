import argparse
from pathlib import Path

from ._collect import collect
from ._render import render


def main():
    parser = argparse.ArgumentParser(description="Render a recorded InstantTensor loading session.")
    parser.add_argument("session", type=Path, help="Directory containing the rank_*.json files")
    parser.add_argument("-o", "--output", type=Path, help="Output file (default: SESSION/timeline.html)")
    args = parser.parse_args()
    output = args.output or args.session / 'timeline.html'
    try:
        html = render(collect(args.session))
        output.write_text(html, encoding='utf-8')
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        parser.error(f"Cannot render {args.session}: {error}")
    print(output)


if __name__ == '__main__':
    main()
