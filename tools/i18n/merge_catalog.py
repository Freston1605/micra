#!/usr/bin/env python3
"""Git merge drivers for the gettext catalogs.

Every branch regenerates ``messages.pot`` and the Spanish catalog, so any two
branches that touch translations conflict on those files. Resolving by picking
a side throws translations away; resolving by hand costs a long manual step on
every merge.

git invokes a driver as ``<command> %O %A %B`` — common ancestor, ours, theirs
— and keeps the merged result in ``%A``. Note that git passes *temporary* paths
there, not the names in the working tree, so the driver is told which kind of
catalog it has on the command line instead of guessing from the file name:

``--template %O %A %B``
    The template is generated from the source tree, so the only correct
    resolution is to regenerate it. The driver runs ``extract`` in the checkout
    and copies the result over ``%A``.

``%O %A %B``
    A translation catalog is unioned by message identity — ``msgid`` plus
    ``msgctxt`` when present — rather than by position, so an entry that only
    one side touched survives on both.

Exit status:
    0  merged (a printed warning means the template could not be regenerated)
    1  two sides translated the same message differently: ``%A`` holds the
       union and git marks the file conflicted for a human to settle
    2  usage or parse error; ``%A`` is left byte-identical
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from babel.messages.catalog import Catalog, Message
from babel.messages.pofile import read_po, write_po

TEMPLATE_FLAG = "--template"
TEMPLATE_PATH = Path("src/polyx/locales/messages.pot")
USAGE = "usage: merge_catalog.py [--template] BASE OURS THEIRS"


def _identity(message: Message) -> tuple[str | None, object]:
    """The key that makes two entries the same message."""
    return (message.context, message.id)


def _index(catalog: Catalog) -> dict[tuple[str | None, object], Message]:
    """Map message identity to message, leaving out the header entry."""
    return {_identity(message): message for message in catalog if message.id}


def _checkout_root() -> Path | None:
    """The checkout whose catalogs are being merged, found from the cwd."""
    for candidate in (Path.cwd(), *Path.cwd().parents):
        if (candidate / "pyproject.toml").is_file() and (
            candidate / "tools" / "i18n" / "cli.py"
        ).is_file():
            return candidate
    return None


def _regenerate_template(ours: Path) -> int:
    """Rebuild the template from the merged sources and copy it over ``%A``."""
    root = _checkout_root()
    if root is None:
        print("merge_catalog: cannot find the checkout to regenerate from", file=sys.stderr)
        return 0  # keep our side; the translation audit will report it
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
        print(f"merge_catalog: could not regenerate the template: {message}", file=sys.stderr)
        return 0
    ours.write_bytes((root / TEMPLATE_PATH).read_bytes())
    return 0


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


def main(argv: list[str] | None = None) -> int:
    """Entry point for git and for the tests."""
    args = list(sys.argv[1:] if argv is None else argv)
    template = bool(args) and args[0] == TEMPLATE_FLAG
    if template:
        args = args[1:]
    if len(args) != 3:
        print(USAGE, file=sys.stderr)
        return 2
    _, ours, theirs = (Path(argument) for argument in args)
    if not ours.is_file() or not theirs.is_file():
        print(USAGE, file=sys.stderr)
        return 2
    if template:
        return _regenerate_template(ours)
    return _merge_translations(ours, theirs)


if __name__ == "__main__":
    raise SystemExit(main())
