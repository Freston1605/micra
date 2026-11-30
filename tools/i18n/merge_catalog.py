#!/usr/bin/env python3
"""Git merge driver for the gettext catalogs.

Every branch regenerates ``messages.pot`` and the Spanish catalog, so any two
branches that touch translations conflict on those files. Resolving by picking
a side throws translations away; resolving by hand costs a long manual step on
every merge.

git invokes this program as::

    merge_catalog.py %O %A %B

where the arguments are the common ancestor, our version and their version.
The merged result is written to ``%A``.

The two catalogs need different treatment:

* ``messages.pot`` is generated from the source tree, so the only correct
  resolution is to regenerate it. The driver runs ``extract`` in the checkout
  that contains ``%A``; if that fails it leaves our side in place and says so,
  because the gate's translation audit would catch a stale template anyway.
* A translation catalog is merged by message identity — ``msgid`` plus
  ``msgctxt`` when present — rather than by position, so an entry that only one
  side touched survives on both.

Exit status:
    0  merged (a printed warning means the template could not be regenerated)
    1  two sides translated the same message differently; ``%A`` holds the
       union and git marks the file conflicted for a human to settle
    2  usage or parse error; ``%A`` is left byte-identical
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from babel.messages.catalog import Catalog, Message
from babel.messages.pofile import read_po, write_po

TEMPLATE_NAME = "messages.pot"
USAGE = "usage: merge_catalog.py BASE OURS THEIRS"


def _identity(message: Message) -> tuple[str | None, object]:
    """The key that makes two entries the same message."""
    return (message.context, message.id)


def _index(catalog: Catalog) -> dict[tuple[str | None, object], Message]:
    """Map message identity to message, leaving out the header entry."""
    return {_identity(message): message for message in catalog if message.id}


def _project_root(path: Path) -> Path | None:
    """The checkout that owns ``path``, found by its marker files."""
    for parent in path.resolve().parents:
        if (parent / "pyproject.toml").is_file() and (
            parent / "tools" / "i18n" / "cli.py"
        ).is_file():
            return parent
    return None


def _regenerate_template(template: Path) -> bool:
    """Rewrite ``template`` from the merged source tree; report success."""
    root = _project_root(template)
    if root is None:
        print(f"merge_catalog: cannot find the checkout for {template}", file=sys.stderr)
        return False
    result = subprocess.run(
        [sys.executable, str(root / "tools" / "i18n" / "cli.py"), "extract"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        message = detail[-1] if detail else f"exit status {result.returncode}"
        print(
            f"merge_catalog: could not regenerate {template.name}: {message}",
            file=sys.stderr,
        )
        return False
    return True


def _merge_translations(ours: Path, theirs: Path) -> int:
    """Union two translation catalogs into ``ours`` by message identity."""
    try:
        with ours.open("rb") as stream:
            catalog = read_po(stream)
        with theirs.open("rb") as stream:
            other = read_po(stream)
    except Exception as error:  # noqa: BLE001 - any parse failure must not write
        print(f"merge_catalog: cannot read a catalog: {error}", file=sys.stderr)
        return 2

    mine = _index(catalog)
    added: list[Message] = []
    conflicts: list[str] = []

    for identity, message in _index(other).items():
        current = mine.get(identity)
        if current is None:
            added.append(message)
            continue
        our_text = current.string or ""
        their_text = message.string or ""
        if our_text and their_text and our_text != their_text:
            # Both sides translated this message and disagree. Keep ours in the
            # file and let git report the conflict to a human.
            conflicts.append(str(identity[1]))
        elif not our_text and their_text:
            current.string = their_text
            current.flags.discard("fuzzy")

    for message in added:
        catalog.add(
            message.id,
            context=message.context,
            string=message.string,
            flags=list(message.flags or ()),
        )

    try:
        with ours.open("wb") as stream:
            write_po(stream, catalog, width=0, sort_output=False)
    except Exception as error:  # noqa: BLE001
        print(f"merge_catalog: cannot write {ours}: {error}", file=sys.stderr)
        return 2

    if conflicts:
        print(
            f"merge_catalog: {len(conflicts)} message(s) translated differently on both "
            f"sides, keeping ours: {', '.join(sorted(conflicts)[:5])}",
            file=sys.stderr,
        )
        return 1
    return 0


def merge(ours: Path, theirs: Path) -> int:
    """Resolve one conflicted catalog into ``ours``."""
    if ours.name == TEMPLATE_NAME:
        if not _regenerate_template(ours):
            # Keep our side; the translation audit will report the stale template.
            return 0
        return 0
    return _merge_translations(ours, theirs)


def main(argv: list[str] | None = None) -> int:
    """Entry point for git and for the tests."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 3:
        print(USAGE, file=sys.stderr)
        return 2
    _, ours, theirs = (Path(argument) for argument in args)
    if not ours.is_file() or not theirs.is_file():
        print(USAGE, file=sys.stderr)
        return 2
    return merge(ours, theirs)


if __name__ == "__main__":
    raise SystemExit(main())
