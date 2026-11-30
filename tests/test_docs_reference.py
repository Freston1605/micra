"""The module reference is generated, so its shape and freshness are testable.

These tests exercise the renderer against a synthetic package: what appears,
what is deliberately left out, whether two runs agree, and whether `check`
notices a page that drifted from its source.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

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
    assert 'description: "Fixes the scale of a photo from a known length."' in page.body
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


def test_a_method_without_a_docstring_is_reported_as_Class_method(tmp_path: Path) -> None:
    """A method gap must be named with its class, and must not hide behind prose.

    Scraping the rendered page for the words `No docstring` missed every method
    gap, because a member section prints `Method of the class.` first, and it
    could attribute a gap to a documented symbol that came before it.
    """
    root = tmp_path
    package = root / "src" / "polyx" / "fake"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        '"""A module."""\n\n\n'
        "class Widget:\n"
        '    """A documented class."""\n\n'
        "    def described(self) -> None:\n"
        '        """Described."""\n\n'
        "    def silent(self, value: int = 0) -> None:\n"
        "        return None\n",
        encoding="utf-8",
    )

    page = next(p for p in reference.build(root) if p.module == "polyx.fake")
    assert page.gaps == ["Widget.silent"]
    assert reference.undocumented([page]) == [("polyx.fake", "Widget.silent")]


def test_a_documented_symbol_is_never_reported_as_a_gap(tmp_path: Path) -> None:
    """The regression the first implementation had: a false positive."""
    root = _package(tmp_path)
    pages = reference.build(root)

    reported = {name for _, name in reference.undocumented(pages)}
    assert "Calibration" not in reported
    assert "Calibration.description" not in reported
    assert "fit_circle" not in reported
    assert reported == {"silent"}


def test_the_gap_list_matches_the_coverage_count(tmp_path: Path) -> None:
    """Both come from the same walk, so they cannot disagree."""
    root = _package(tmp_path)
    for page in reference.build(root):
        if page.total:
            assert len(page.gaps) == page.total - page.documented


def test_frontmatter_is_valid_yaml_even_with_a_colon_in_the_summary(tmp_path: Path) -> None:
    """A docstring summary with ': ' must not break the page's frontmatter."""
    import yaml

    root = tmp_path
    package = root / "src" / "polyx" / "fake"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        '"""Two-stage detection: a detector proposes boxes, a segmenter refines them."""\n',
        encoding="utf-8",
    )

    page = next(p for p in reference.build(root) if p.module == "polyx.fake")
    frontmatter = page.body.split("---")[1]
    parsed = yaml.safe_load(frontmatter)

    assert parsed["description"] == (
        "Two-stage detection: a detector proposes boxes, a segmenter refines them."
    )


def test_a_classmethod_and_a_staticmethod_render_their_decorator(tmp_path: Path) -> None:
    """The reference must not make a classmethod look like an instance method."""
    root = tmp_path
    package = root / "src" / "polyx" / "fake"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        '"""A module."""\n\n\n'
        "class Widget:\n"
        '    """A widget."""\n\n'
        "    @classmethod\n"
        "    def build(cls) -> Widget:\n"
        '        """Builds one."""\n\n'
        "    @staticmethod\n"
        "    def helper(value: int) -> int:\n"
        '        """Doubles it."""\n',
        encoding="utf-8",
    )

    page = next(p for p in reference.build(root) if p.module == "polyx.fake")
    assert "@classmethod\ndef build(cls) -> Widget" in page.body
    assert "@staticmethod\ndef helper(value: int) -> int" in page.body


def test_only_matches_a_module_and_its_children_not_a_sibling_prefix(tmp_path: Path) -> None:
    """`--only polyx.core` must not render `polyx.corex`."""
    root = tmp_path
    for name in ("fake", "fakey"):
        package = root / "src" / "polyx" / name
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(f'"""{name}."""\n', encoding="utf-8")

    rendered = {page.module for page in reference.build(root, only="polyx.fake")}

    assert rendered == {"polyx.fake"}


def test_an_orphan_page_is_reported(tmp_path: Path) -> None:
    """A page for a module that no longer exists must not sit there unremarked."""
    root = _package(tmp_path)
    pages = reference.build(root)
    reference.write(pages, root)
    stale_page = next(p for p in pages if p.module == "polyx.fake.silent")
    (root / "src" / "polyx" / "fake" / "silent.py").unlink()
    remaining = reference.build(root)

    assert reference.orphans(remaining, root) == [stale_page.path]


def test_a_stale_landing_page_is_reported(tmp_path: Path) -> None:
    """`check` must notice a landing page that no longer matches the corpus."""
    root = _package(tmp_path)
    pages = reference.build(root)
    reference.write(pages, root)

    assert not reference.index_is_current(pages, root)
    reference.write_index(pages, root)
    assert reference.index_is_current(pages, root)

    (root / reference.OUTPUT / "index.md").write_text("hand written\n", encoding="utf-8")
    assert not reference.index_is_current(pages, root)


def test_a_syntax_error_names_the_module(tmp_path: Path) -> None:
    """One broken module must say which file is broken."""
    root = tmp_path
    package = root / "src" / "polyx" / "broken"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("def f(:\n", encoding="utf-8")

    with pytest.raises(SyntaxError) as caught:
        reference.build(root)

    assert "broken" in str(caught.value.filename)


def test_the_cli_runs_as_a_script_without_pythonpath() -> None:
    """`python tools/docs/cli.py check` is what the README tells people to run."""
    import subprocess

    repo = Path(__file__).resolve().parents[1]
    environment = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, "tools/docs/cli.py", "check"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )

    assert "ModuleNotFoundError" not in (result.stdout + result.stderr)
    assert "No module named 'tools'" not in (result.stdout + result.stderr)
