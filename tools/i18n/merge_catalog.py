#!/usr/bin/env python3
"""Git merge driver for the translation catalogs.

Every branch regenerates ``messages.pot`` and the Spanish catalog, so any two
branches that touch translations conflict on those files. Resolving by picking
a side throws translations away; resolving by hand costs a long manual step on
every merge.

git invokes a driver as ``<command> %O %A %B`` — common ancestor, ours, theirs
— and keeps the merged result in ``%A``. The paths git passes are temporary
files, not the names in the working tree, which is why the driver describes a
behaviour rather than guessing from a file name.

This program merges a *translation* catalog: it unions the two sides by message
identity — ``msgid`` plus ``msgctxt`` when present — instead of by position, so
an entry that only one side touched survives on both. The generated template is
not merged here: it is regenerated from source by the ``post-merge`` hook that
``install-merge-driver`` writes, because git runs a merge driver before the
other side's files are in the working tree and any regeneration at that moment
would describe a half-merged tree.

Exit status:
    0  merged
    1  two sides translated the same message differently: ``%A`` holds the
       union and git marks the file conflicted for a human to settle
    2  usage or parse error; ``%A`` is left byte-identical
"""

from __future__ import annotations

import sys
from pathlib import Path

from babel.messages.catalog import Catalog, Message
from babel.messages.pofile import read_po, write_po

USAGE = "usage: merge_catalog.py BASE OURS THEIRS"


def _identity(message: Message) -> tuple[str | None, object]:
    """The key that makes two entries the same message."""
    return (message.context, message.id)


def _index(catalog: Catalog) -> dict[tuple[str | None, object], Message]:
    """Map message identity to message, leaving out the header entry."""
    return {_identity(message): message for message in catalog if message.id}


def merge(ours: Path, theirs: Path) -> int:
    """Union the two catalogs into ``ours``; return the exit status."""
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


def main(argv: list[str] | None = None) -> int:
    """Entry point for git and for the tests."""
    args = list(sys.argv[1:] if argv is None else argv)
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
