"""Command line for the generated module reference.

``build`` renders `docs/reference` from `src/polyx`; ``check`` fails when the
committed tree no longer matches the source, which is what keeps the reference
honest without anyone remembering to rebuild it.

Run it either way — the repository root is put on the path here, so
`python tools/docs/cli.py check` works exactly like `python -m tools.docs.cli
check`. `tools/check_i18n.py` does the same thing for the same reason: without
it, running the file as a script puts `tools/docs` first on `sys.path` and
`import tools.docs` has nothing to find.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.docs import generate_reference as reference  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    """The command line surface."""
    parser = argparse.ArgumentParser(
        prog="docs", description="Generate and check the module reference."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="render docs/reference from the source tree")
    build.add_argument(
        "--only",
        help="restrict to one module or its submodules, for example polyx.core",
    )
    commands.add_parser("check", help="fail when a page is missing, stale or orphaned")
    commands.add_parser("gaps", help="list public symbols that carry no docstring")
    return parser


def _check(root: Path) -> int:
    """Compare the committed reference with what the source renders."""
    pages = reference.build(root)
    absent = reference.missing(pages, root)
    changed = reference.drifted(pages, root)
    extra = reference.orphans(pages, root)
    index_ok = reference.index_is_current(pages, root)

    for label, paths in (
        ("page(s) missing", absent),
        ("page(s) out of date", changed),
        ("page(s) no module explains", extra),
    ):
        if not paths:
            continue
        print(f"{len(paths)} {label}:", file=sys.stderr)
        for path in paths[:10]:
            print(f"  {path}", file=sys.stderr)
        if len(paths) > 10:
            print(f"  ... and {len(paths) - 10} more", file=sys.stderr)
    if not index_ok:
        print(
            "the landing page (docs/reference/index.md) is missing or out of date",
            file=sys.stderr,
        )

    if absent or changed or extra or not index_ok:
        print("run `python tools/docs/cli.py build`", file=sys.stderr)
        return 1
    print(f"module reference is current ({len(pages)} pages)")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run one command and return its exit status."""
    args = _parser().parse_args(argv)

    if args.command == "build":
        pages = reference.build(ROOT, only=args.only)
        reference.write(pages, ROOT)
        if not args.only:
            reference.write_index(reference.build(ROOT), ROOT)
        print(f"rendered {len(pages)} page(s)")
        return 0

    if args.command == "check":
        return _check(ROOT)

    gaps = reference.undocumented(reference.build(ROOT))
    for module, name in gaps:
        print(f"{module}\t{name}")
    print(f"{len(gaps)} public symbol(s) without a docstring", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
