"""Command line for the generated module reference.

``build`` renders `docs/reference` from `src/polyx`; ``check`` fails when the
committed pages no longer match the source, which is what keeps the reference
honest without anyone remembering to rebuild it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _parser() -> argparse.ArgumentParser:
    """The command line surface."""
    parser = argparse.ArgumentParser(
        prog="docs", description="Generate and check the module reference."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="render docs/reference from the source tree")
    build.add_argument(
        "--only", help="restrict to one dotted module prefix, for example polyx.core"
    )
    commands.add_parser("check", help="fail when a committed page is stale or missing")
    commands.add_parser("gaps", help="list public symbols that carry no docstring")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one command and return its exit status."""
    args = _parser().parse_args(argv)
    from tools.docs import generate_reference as reference

    pages = reference.build(ROOT, only=getattr(args, "only", None))

    if args.command == "build":
        written = reference.write(pages, ROOT)
        if not args.only:
            written.append(reference.write_index(reference.build(ROOT), ROOT))
        print(f"rendered {len(pages)} page(s)")
        return 0

    if args.command == "check":
        stale = reference.stale(pages, ROOT)
        if stale:
            print("the module reference is out of date:", file=sys.stderr)
            for path in stale[:20]:
                print(f"  {path}", file=sys.stderr)
            if len(stale) > 20:
                print(f"  ... and {len(stale) - 20} more", file=sys.stderr)
            print("run `python tools/docs/cli.py build`", file=sys.stderr)
            return 1
        print(f"module reference is current ({len(pages)} pages)")
        return 0

    gaps = reference.undocumented(pages)
    for module, name in gaps:
        print(f"{module}\t{name}")
    print(f"{len(gaps)} public symbol(s) without a docstring", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
