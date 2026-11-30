#!/usr/bin/env python3
"""The gettext workflow: extract, update, compile, audit and pseudo-locale.

Run from anywhere in the checkout::

    python tools/i18n/cli.py extract   # regenerate src/polyx/locales/messages.pot
    python tools/i18n/cli.py update    # merge the template into every catalog
    python tools/i18n/cli.py compile   # write the .mo files the runtime reads
    python tools/i18n/cli.py audit     # the gate: fail on any drift
    python tools/i18n/cli.py pseudo    # generate the development pseudo-locale

Extraction, update and compile need Babel (a build dependency). The audit is
standard-library only, so pre-commit can run it in its isolated environment.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.i18n import audit  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Dispatch one subcommand."""
    parser = argparse.ArgumentParser(prog="tools/i18n/cli.py", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("extract", help="regenerate the committed template")
    subparsers.add_parser("update", help="merge the template into every catalog")
    compile_parser = subparsers.add_parser("compile", help="compile every catalog")
    compile_parser.add_argument(
        "--pseudo", action="store_true", help="also compile the development pseudo-locale"
    )
    subparsers.add_parser("audit", help="fail on any catalog drift")
    subparsers.add_parser("pseudo", help="generate the development pseudo-locale")
    subparsers.add_parser(
        "install-merge-driver",
        help="register the git merge driver for the catalogs in this clone",
    )
    args = parser.parse_args(argv)

    if args.command == "audit":
        return _audit(ROOT)
    if args.command == "install-merge-driver":
        return install_merge_driver(ROOT)
    if args.command == "extract":
        from tools.i18n import catalog

        print(catalog.write_template(ROOT))
        return 0
    if args.command == "update":
        from tools.i18n import catalog

        for path in catalog.update_catalogs(ROOT):
            print(path)
        return 0
    if args.command == "compile":
        from tools.i18n import catalog

        for path in catalog.compile_catalogs(ROOT, include_pseudo=args.pseudo):
            print(path)
        return 0
    if args.command == "pseudo":
        from tools.i18n import pseudo

        print(pseudo.generate(ROOT))
        print(f"Select it with POLYX_LOCALE={pseudo.TAG}")
        return 0
    return 2


def _audit(root: Path) -> int:
    findings = audit.audit_tree(root)
    if findings:
        audit.report(findings)
        print(f"{len(findings)} translation finding(s)", file=sys.stderr)
        return 1
    print("translation audit clean")
    return 0


def _git() -> str:
    """Absolute path to git, so a release build cannot pick up another binary."""
    found = shutil.which("git")
    if found is None:
        raise SystemExit("git is not on PATH")
    return found


def install_merge_driver(root: Path) -> int:
    """Register the catalog merge drivers and the post-merge hook.

    The settings are local to this clone, so a fresh clone has to run this
    again. Idempotent: the hook is rewritten from our own template, and an
    unrelated hook, if one exists, is left alone with a warning.
    """
    script = root / "tools" / "i18n" / "merge_catalog.py"
    if not script.is_file():
        print(f"missing merge driver: {script}", file=sys.stderr)
        return 1

    settings = (
        # The template is generated: keep our side here and let the post-merge
        # hook rebuild it once the whole tree is in place.
        ("merge.catalog-template.name", "Gettext template driver (keep ours)"),
        ("merge.catalog-template.driver", "true"),
        ("merge.catalog-union.name", "Gettext catalog merge driver"),
        ("merge.catalog-union.driver", f'"{sys.executable}" "{script}" %O %A %B'),
    )
    for key, value in settings:
        result = subprocess.run(
            [_git(), "config", "--local", key, value],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            print(result.stderr.strip() or f"git config {key} failed", file=sys.stderr)
            return 1
        print(f"{key} = {value}")

    return install_post_merge_hook(root)


HOOK_MARKER = "# Installed by tools/i18n/cli.py install-merge-driver"


def install_post_merge_hook(root: Path) -> int:
    """Write a post-merge hook that rebuilds the template after a merge.

    A merge driver runs before the other side's files exist in the working
    tree, so the template cannot be regenerated there. This hook runs once the
    merge is finished, which is the first moment `extract` describes the
    merged sources.
    """
    hooks_result = subprocess.run(
        [_git(), "rev-parse", "--git-path", "hooks"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if hooks_result.returncode != 0:
        print(hooks_result.stderr.strip() or "cannot locate the hooks directory", file=sys.stderr)
        return 1
    hooks = Path(hooks_result.stdout.strip())
    if not hooks.is_absolute():
        hooks = root / hooks
    if not hooks.is_dir():
        print(f"no hooks directory at {hooks}", file=sys.stderr)
        return 1
    hook = hooks / "post-merge"
    if hook.exists() and HOOK_MARKER not in hook.read_text(encoding="utf-8", errors="replace"):
        print(f"left alone: {hook} is not ours", file=sys.stderr)
        return 0
    script = root / "tools" / "i18n" / "cli.py"
    if not script.is_file():
        print(f"missing catalog CLI: {script}", file=sys.stderr)
        return 1
    hook.write_text(
        "#!/bin/sh\n"
        f"{HOOK_MARKER}\n"
        "# The gettext template is generated, so a merge leaves it stale.\n"
        "# Rebuilding it here keeps the tree consistent without a manual step.\n"
        "# This must run in the tree that was merged: in a worktree that is not\n"
        "# the checkout the hook was installed from, and regenerating the wrong\n"
        "# tree leaves the merged one stale while dirtying somebody else's.\n"
        'cd "$(git rev-parse --show-toplevel)" 2>/dev/null || exit 0\n'
        f'"{sys.executable}" tools/i18n/cli.py extract >/dev/null 2>&1 || true\n',
        encoding="utf-8",
        newline="\n",
    )
    hook.chmod(0o755)
    print(f"post-merge hook = {hook}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
