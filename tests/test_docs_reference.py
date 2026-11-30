"""The module reference is generated, so its shape and freshness are testable.

These tests exercise the renderer against a synthetic package: what appears,
what is deliberately left out, whether two runs agree, and whether `check`
notices a page that drifted from its source.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.docs import generate_reference as reference

MODULE = '''"""Fixes the scale of a photo from a known length."""

from __future__ import annotations

PUBLIC_LIMIT = 42
"""Not a docstring -- a module comment is not collected."""

_LONG = "x" * 200


class Calibration:
    """Scale of an image and how it was obtained."""

    def __init__(self, um_por_px: float = 0.0) -> None:
        self.um_por_px = um_por_px

    def description(self, lang: str = "en") -> str:
        """Short sentence for the interface.

        English is the source language and the message id.
        """

    @property
    def valid(self) -> bool:
        """Whether the scale can be used."""
        return self.um_por_px > 0

    def _hidden(self) -> None:
        """Private helpers stay out of the reference."""


def fit_circle(points: list[tuple[float, float]], *, strict: bool = True) -> float:
    """Fit a circle through the points."""


def _internal() -> None:
    """Not public."""


async def fetch(url: str) -> bytes:
    """Read a resource."""
'''

UNDOCUMENTED_MODULE = '''"""A module whose functions say nothing."""


def silent(value: int) -> int:
    return value
'''


def _package(root: Path) -> Path:
    """Create a small ``src/polyx`` tree and return its root."""
    package = root / "src" / "polyx" / "fake"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(MODULE, encoding="utf-8")
    (package / "silent.py").write_text(UNDOCUMENTED_MODULE, encoding="utf-8")
    return root


def test_a_page_carries_frontmatter_the_module_docstring_and_coverage(tmp_path: Path) -> None:
    root = _package(tmp_path)
    pages = {page.module: page for page in reference.build(root)}

    page = pages["polyx.fake"]
    assert page.body.startswith("---\ntitle: polyx.fake\n")
    assert "description: Fixes the scale of a photo from a known length." in page.body
    assert "# polyx.fake" in page.body
    assert "Fixes the scale of a photo from a known length." in page.body
    assert page.body.rstrip().endswith("```")


def test_private_names_are_left_out(tmp_path: Path) -> None:
    root = _package(tmp_path)
    page = next(p for p in reference.build(root) if p.module == "polyx.fake")

    assert "_hidden" not in page.body
    assert "_internal" not in page.body
    assert "_LONG" not in page.body


def test_a_class_renders_its_signature_methods_and_properties(tmp_path: Path) -> None:
    root = _package(tmp_path)
    page = next(p for p in reference.build(root) if p.module == "polyx.fake")

    assert "### `Calibration`" in page.body
    assert "class Calibration" in page.body
    assert "#### `description`" in page.body
    assert "def description(self, lang: str = 'en') -> str" in page.body
    assert "#### `valid`" in page.body
    # A property has no call signature to show.
    assert "def valid(self) -> bool" not in page.body


def test_a_function_renders_positional_keyword_only_and_async(tmp_path: Path) -> None:
    root = _package(tmp_path)
    page = next(p for p in reference.build(root) if p.module == "polyx.fake")

    assert (
        "def fit_circle(points: list[tuple[float, float]], *, strict: bool = True) -> float"
        in page.body
    )
    assert "async def fetch(url: str) -> bytes" in page.body


def test_a_constant_is_shown_with_its_value(tmp_path: Path) -> None:
    root = _package(tmp_path)
    page = next(p for p in reference.build(root) if p.module == "polyx.fake")

    assert "`PUBLIC_LIMIT`" in page.body
    assert "PUBLIC_LIMIT = 42" in page.body


def test_a_symbol_without_a_docstring_is_marked_and_counted_as_a_gap(tmp_path: Path) -> None:
    root = _package(tmp_path)
    pages = {page.module: page for page in reference.build(root)}

    silent = pages["polyx.fake.silent"]
    assert reference.UNDOCUMENTED in silent.body
    assert silent.documented == 0
    assert silent.total == 1


def test_coverage_counts_class_members(tmp_path: Path) -> None:
    root = _package(tmp_path)
    page = next(p for p in reference.build(root) if p.module == "polyx.fake")

    # Calibration, description, valid, fit_circle, fetch are documented;
    # __init__ and the private helpers are not counted at all.
    assert page.documented == 5
    assert page.total == 5


def test_rendering_twice_gives_the_same_bytes(tmp_path: Path) -> None:
    root = _package(tmp_path)
    first = {page.module: page.body for page in reference.build(root)}
    second = {page.module: page.body for page in reference.build(root)}

    assert first == second


def test_writing_then_checking_finds_nothing_stale(tmp_path: Path) -> None:
    root = _package(tmp_path)
    reference.write(reference.build(root), root)

    assert reference.stale(reference.build(root), root) == []


def test_an_edited_page_is_reported_stale(tmp_path: Path) -> None:
    root = _package(tmp_path)
    pages = reference.build(root)
    reference.write(pages, root)
    page = next(p for p in pages if p.module == "polyx.fake")
    (root / page.path).write_text(page.body + "\nA hand edit.\n", encoding="utf-8")

    assert reference.stale(pages, root) == [page.path]


def test_a_missing_page_is_reported_stale(tmp_path: Path) -> None:
    root = _package(tmp_path)
    pages = reference.build(root)
    reference.write(pages, root)
    page = next(p for p in pages if p.module == "polyx.fake.silent")
    (root / page.path).unlink()

    assert reference.stale(pages, root) == [page.path]
    assert reference.missing(pages, root) == [page.path]


def test_only_restricts_the_render_to_one_prefix(tmp_path: Path) -> None:
    root = _package(tmp_path)

    pages = reference.build(root, only="polyx.fake.silent")

    assert [page.module for page in pages] == ["polyx.fake.silent"]


def test_the_index_totals_match_the_pages(tmp_path: Path) -> None:
    root = _package(tmp_path)
    pages = reference.build(root)
    landing = reference.index(pages)

    documented = sum(page.documented for page in pages)
    total = sum(page.total for page in pages)
    assert f"{documented} of {total} public symbols documented" in landing
    assert "[`polyx.fake`]" in landing
