"""The catalog merge driver resolves a translation conflict without losing text.

Two branches that both add strings regenerate `messages.pot` and the Spanish
catalog, so git conflicts on them in text position. The driver merges by
message identity instead, and regenerates the generated template.

The driver is exercised the way git runs it — a subprocess with three paths —
because that contract is what the `.gitattributes` binding depends on.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from babel.messages.catalog import Catalog
from babel.messages.pofile import read_po, write_po

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "tools" / "i18n" / "merge_catalog.py"


def _catalog(path: Path, entries: dict[str, str]) -> Path:
    """Write a small catalog with the given msgid to msgstr pairs."""
    catalog = Catalog(project="test", version="1", locale="es")
    for msgid, msgstr in entries.items():
        catalog.add(msgid, string=msgstr)
    with path.open("wb") as stream:
        write_po(stream, catalog, width=0, sort_output=False)
    return path


def _strings(path: Path) -> dict[str, str]:
    """Read a catalog back as msgid to msgstr."""
    with path.open("rb") as stream:
        catalog = read_po(stream)
    return {message.id: message.string for message in catalog if message.id}


def _titles(path: Path) -> dict[str, list[str]]:
    """Read a catalog back as msgid to Babel flags."""
    with path.open("rb") as stream:
        catalog = read_po(stream)
    return {message.id: list(message.flags) for message in catalog if message.id}


def _run(base: Path, ours: Path, theirs: Path) -> subprocess.CompletedProcess:
    """Invoke the driver exactly as git does, with git's temporary paths."""
    return subprocess.run(
        [sys.executable, str(DRIVER), str(base), str(ours), str(theirs)],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def three(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A base plus two sides that each add a different string."""
    base = _catalog(tmp_path / "base.po", {"Shared": "Compartido"})
    ours = _catalog(tmp_path / "ours.po", {"Shared": "Compartido", "Ours": "Nuestro"})
    theirs = _catalog(tmp_path / "theirs.po", {"Shared": "Compartido", "Theirs": "Suyo"})
    return base, ours, theirs


def test_disjoint_entries_are_unioned_once_each(three) -> None:
    base, ours, theirs = three
    result = _run(base, ours, theirs)
    assert result.returncode == 0, result.stderr
    strings = _strings(ours)
    assert strings["Ours"] == "Nuestro"
    assert strings["Theirs"] == "Suyo"
    assert strings["Shared"] == "Compartido"
    assert len(strings) == 3


def test_identical_translations_are_kept_once(tmp_path: Path) -> None:
    base = _catalog(tmp_path / "base.po", {"Both": ""})
    ours = _catalog(tmp_path / "ours.po", {"Both": "Ambos"})
    theirs = _catalog(tmp_path / "theirs.po", {"Both": "Ambos"})
    result = _run(base, ours, theirs)
    assert result.returncode == 0, result.stderr
    strings = _strings(ours)
    assert strings == {"Both": "Ambos"}
    assert "fuzzy" not in _titles(ours)["Both"]


def test_an_empty_side_takes_the_translation_and_drops_fuzzy(tmp_path: Path) -> None:
    base = _catalog(tmp_path / "base.po", {"Entry": ""})
    ours = _catalog(tmp_path / "ours.po", {"Entry": ""})
    theirs = _catalog(tmp_path / "theirs.po", {"Entry": "Entrada"})
    result = _run(base, ours, theirs)
    assert result.returncode == 0, result.stderr
    assert _strings(ours)["Entry"] == "Entrada"
    assert "fuzzy" not in _titles(ours)["Entry"]


def test_different_translations_stop_for_a_human(tmp_path: Path) -> None:
    base = _catalog(tmp_path / "base.po", {"Clash": ""})
    ours = _catalog(tmp_path / "ours.po", {"Clash": "Uno"})
    theirs = _catalog(tmp_path / "theirs.po", {"Clash": "Otro"})
    result = _run(base, ours, theirs)
    assert result.returncode == 1
    assert "Clash" in result.stderr
    # The union is still written so the human can see both sides.
    assert _strings(ours)["Clash"] == "Uno"


def test_a_malformed_catalog_exits_two_and_leaves_ours_alone(tmp_path: Path) -> None:
    base = _catalog(tmp_path / "base.po", {"Entry": "Entrada"})
    ours = _catalog(tmp_path / "ours.po", {"Entry": "Entrada"})
    before = ours.read_bytes()
    broken = tmp_path / "theirs.po"
    broken.write_bytes(b"\xff\xfe\x00 not a gettext catalog")
    result = _run(base, ours, broken)
    assert result.returncode == 2
    assert ours.read_bytes() == before


def test_isolated_driver_reports_a_missing_argument() -> None:
    result = subprocess.run(
        [sys.executable, str(DRIVER), "only-one-path"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "usage" in result.stderr.lower()


def test_install_registers_both_drivers_and_a_post_merge_hook(tmp_path: Path) -> None:
    """The install command is what a fresh clone runs once."""
    repo = tmp_path / "repo"
    (repo / "tools" / "i18n").mkdir(parents=True)
    (repo / "tools" / "i18n" / "merge_catalog.py").write_text("# driver\n", encoding="utf-8")
    (repo / "tools" / "i18n" / "cli.py").write_text("# cli\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)

    from tools.i18n import cli

    assert cli.install_merge_driver(repo) == 0
    config = subprocess.run(
        ["git", "config", "--local", "--get-regexp", "^merge\\."],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "merge.catalog-union.driver" in config
    assert "merge.catalog-template.driver true" in config

    hook = repo / ".git" / "hooks" / "post-merge"
    assert hook.is_file() and hook.stat().st_mode & 0o111
    text = hook.read_text(encoding="utf-8")
    assert "extract" in text
    # The hook must run in the tree that was merged. Baking in the install-time
    # path made a merge in a worktree regenerate the original checkout instead.
    assert 'cd "$(git rev-parse --show-toplevel)"' in text
    assert str(repo / "tools") not in text

    # Running it again is harmless and leaves the same hook in place.
    assert cli.install_merge_driver(repo) == 0
    assert hook.is_file()


def test_install_leaves_a_foreign_post_merge_hook_alone(tmp_path: Path) -> None:
    """Someone else's hook must not be overwritten silently."""
    repo = tmp_path / "repo"
    (repo / "tools" / "i18n").mkdir(parents=True)
    (repo / "tools" / "i18n" / "merge_catalog.py").write_text("# driver\n", encoding="utf-8")
    (repo / "tools" / "i18n" / "cli.py").write_text("# cli\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    hook = repo / ".git" / "hooks" / "post-merge"
    hook.write_text("#!/bin/sh\necho mine\n", encoding="utf-8")

    from tools.i18n import cli

    assert cli.install_merge_driver(repo) == 0
    assert "echo mine" in hook.read_text(encoding="utf-8")
