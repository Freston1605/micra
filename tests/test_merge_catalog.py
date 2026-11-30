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


def _run(
    base: Path, ours: Path, theirs: Path, *, template: bool = False
) -> subprocess.CompletedProcess:
    """Invoke the driver exactly as git does, with git's temporary paths."""
    arguments = [sys.executable, str(DRIVER)]
    if template:
        arguments.append("--template")
    arguments += [str(base), str(ours), str(theirs)]
    return subprocess.run(arguments, capture_output=True, text=True, check=False)


@pytest.fixture
def three(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A base plus two sides that each add a different string."""
    base = _catalog(tmp_path / "base.po", {"Shared": "Compartido"})
    ours = _catalog(tmp_path / "ours.po", {"Shared": "Compartido", "Ours": "Nuestro"})
    theirs = _catalog(
        tmp_path / "theirs.po", {"Shared": "Compartido", "Theirs": "Suyo"}
    )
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


def test_the_template_is_regenerated_from_the_merged_sources(tmp_path: Path) -> None:
    """`--template` rebuilds from source instead of unioning entries."""
    root = tmp_path / "checkout"
    (root / "tools" / "i18n").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    (root / "tools" / "i18n" / "cli.py").write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "target = Path('src/polyx/locales/messages.pot')\n"
        "target.parent.mkdir(parents=True, exist_ok=True)\n"
        "target.write_text('msgid \"\"\\nmsgstr \"\"\\n\\nmsgid \"From source\"\\nmsgstr \"\"\\n')\n",
        encoding="utf-8",
    )
    ours = root / "merged.pot"
    theirs = root / "theirs.pot"
    ours.write_text('msgid ""\nmsgstr ""\n\nmsgid "Ours"\nmsgstr ""\n', encoding="utf-8")
    theirs.write_text('msgid ""\nmsgstr ""\n\nmsgid "Theirs"\nmsgstr ""\n', encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(DRIVER), "--template", str(ours), str(ours), str(theirs)],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    merged = ours.read_text(encoding="utf-8")
    assert "From source" in merged
    assert "Ours" not in merged and "Theirs" not in merged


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
