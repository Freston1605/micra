"""Size by folder stays descriptive and groups by full folder identity (#225).

Two folders with the same basename under different parents are two sampling
groups, not one. The section keeps the boxplots, the group sizes, the particle
counts and the spread, and it never emits an inferential test: the independent
sampling unit and the repeat-capture structure are not recorded, so a p value
over individual particles would be pseudoreplication.
"""

from __future__ import annotations

import base64
import re
from pathlib import Path

import pytest

from polyx.core.report_metrics import _FOLDER_LABEL_PARTS, _folder_labels

PNG_URI_RE = re.compile(r"data:image/png;base64,[A-Za-z0-9+/=]+")


@pytest.fixture(autouse=True)
def _english_report(selected_language):
    """Render the descriptive section in English; the seam restores it."""
    selected_language("en")


def _state_with_two_sites(tmp_path: Path):
    """Benign run with two same-named folders under different parents.

    ``photos/north/site`` and ``photos/south/site`` hold two photographs each.
    Their sizes are set by hand so the expected median and interquartile range
    are arithmetic, not a property of the synthetic disc.
    """
    from tests.report_fixtures import ALIAS_BENIGNO, _construir_estado

    root = tmp_path / "photos"
    state = _construir_estado(
        root,
        [
            "north/site/one.png",
            "north/site/two.png",
            "south/site/one.png",
            "south/site/two.png",
        ],
        [ALIAS_BENIGNO],
    )
    sizes = {
        Path("north/site/one.png"): 10.0,
        Path("north/site/two.png"): 30.0,
        Path("south/site/one.png"): 100.0,
        Path("south/site/two.png"): 300.0,
    }
    for rows in state.results.values():
        for row in rows:
            row.predictions[0].length_um = sizes[row.image_path.relative_to(root)]
    return state


def _context(state):
    from polyx.gui.report import batch, sections
    from polyx.gui.report.context import ReportContext

    metrics = batch.compute_batch_metrics(state, None)
    lot = batch.compute_lot_forms(state, metrics)
    return ReportContext(
        run=state,
        batch=metrics,
        lot=lot,
        shape_bodies=sections.compute_shape_bodies(state, lot),
        max_gallery=60,
        max_records=12,
    )


def _folder_body(tmp_path: Path, state=None) -> str:
    import polyx.gui.report.sections as sections

    return sections.build_size_by_folder(_context(state or _state_with_two_sites(tmp_path)))


def test_same_named_folders_are_two_groups(tmp_path):
    """The full folder path is the group, not the trailing component."""
    body = _folder_body(tmp_path)

    assert "<td>…/north/site</td>" in body
    assert "<td>…/south/site</td>" in body
    # Two rows, each with its own photographs, particles, median and IQR.
    assert body.count("<tr><td>…/") == 2


def test_size_by_folder_keeps_descriptive_counts_and_spread(tmp_path):
    """Boxplot and per-group photograph/particle counts, median and IQR stay."""
    body = _folder_body(tmp_path)

    assert "data:image/png;base64," in body
    assert "<th>Photographs with size</th>" in body
    assert (
        "<td>…/north/site</td><td class='r'>2</td><td class='r'>2</td>"
        "<td class='r'>20.0</td><td class='r'>10.0</td>" in body
    )
    assert (
        "<td>…/south/site</td><td class='r'>2</td><td class='r'>2</td>"
        "<td class='r'>200.0</td><td class='r'>100.0</td>" in body
    )


def test_size_by_folder_emits_no_inferential_statement(tmp_path):
    """No Kruskal-Wallis, no H, no p value, no significance verdict."""
    body = PNG_URI_RE.sub("", _folder_body(tmp_path))

    for token in ("Kruskal", "H=", "p=", "significant", "not significant"):
        assert token not in body


def test_size_by_folder_states_the_no_test_choice(tmp_path):
    """The reader sees a deliberate descriptive choice, not a missing result."""
    body = _folder_body(tmp_path)

    assert "No significance test is applied" in body
    assert "independent sampling unit" in body
    assert "repeat-capture structure" in body


def test_per_photo_pass_does_not_pool_same_named_folders(tmp_path):
    """Two folder headings, each with its own two photographs."""
    body = _folder_body(tmp_path)

    assert body.count("(2 photographs)") == 2
    assert "<strong>…/north/site</strong>" in body
    assert "<strong>…/south/site</strong>" in body
    # One boxplot for the folders plus one per folder, never a merged group.
    assert body.count("data:image/png;base64,") == 3


@pytest.mark.parametrize(
    ("parent", "filename"),
    [("$x_$", "a.png"), ("special", "$x_$.png")],
    ids=["folder-label", "filename-tick"],
)
def test_path_metacharacters_render_in_size_plots(tmp_path, parent, filename):
    from tests.report_fixtures import ALIAS_BENIGNO, _construir_estado

    state = _construir_estado(
        tmp_path,
        [f"{parent}/site/{filename}", f"{parent}/site/c.png", "ordinary/site/b.png"],
        [ALIAS_BENIGNO],
    )

    body = _folder_body(tmp_path, state)

    assert f"<td>…/{parent}/site</td>" in body
    assert "<td>…/ordinary/site</td>" in body
    assert f"<strong>…/{parent}/site</strong>" in body
    assert str(tmp_path) not in body
    plots = PNG_URI_RE.findall(body)
    assert len(plots) == 2
    for plot in plots:
        png = base64.b64decode(plot.split(",", 1)[1], validate=True)
        assert png.startswith(b"\x89PNG\r\n\x1a\n")


def test_folder_labels_are_unique_and_hide_the_absolute_path(tmp_path):
    """Display labels name colliding folders without leaking machine paths."""
    north = (tmp_path / "photos" / "north" / "site").resolve()
    south = (tmp_path / "photos" / "south" / "site").resolve()
    labels = _folder_labels([north, south])

    assert set(labels) == {north, south}
    assert labels[north] == "…/north/site"
    assert labels[south] == "…/south/site"
    assert labels[north] != labels[south]
    assert str(tmp_path) not in labels[north]
    assert str(tmp_path) not in labels[south]


def test_folder_labels_number_identical_component_sequences():
    """A relative and an absolute folder with the same components stay unique."""
    # The same component sequence reached as an absolute and a relative path.
    absolute = Path("/same/site")
    relative = Path("same/site")
    labels = _folder_labels([absolute, relative])

    assert all(label.startswith("…/same/site") for label in labels.values())
    assert sorted(labels.values()) == ["…/same/site", "…/same/site (2)"]


def test_folder_labels_cap_deep_identical_tails(tmp_path):
    """A deep shared tail stays short and the suffix distinguishes the folders."""
    first = tmp_path / "a" / "w" / "v" / "site"
    second = tmp_path / "b" / "w" / "v" / "site"
    labels = _folder_labels([first, second])

    assert sorted(labels.values()) == ["…/w/v/site", "…/w/v/site (2)"]
    for label in labels.values():
        assert label.count("/") == _FOLDER_LABEL_PARTS
        assert str(tmp_path) not in label


def test_folder_labels_resolve_a_suffix_that_is_another_folder_name(tmp_path):
    """A generated `` (2)`` cannot collide with a folder literally named so."""
    folders = [
        tmp_path / "a" / "w" / "v" / "site",
        tmp_path / "b" / "w" / "v" / "site",
        tmp_path / "c" / "w" / "v" / "site (2)",
        tmp_path / "d" / "w" / "v" / "site (2)",
    ]
    labels = _folder_labels(folders)

    assert len(labels) == 4
    assert len(set(labels.values())) == 4
    for label in labels.values():
        assert label.startswith("…/w/v/site")


def test_the_section_body_never_carries_the_absolute_path(tmp_path):
    """Neither the table, nor a heading, nor a label leaks tmp_path."""
    body = _folder_body(tmp_path)

    assert str(tmp_path) not in body
    assert "…/north/site" in body
    assert "…/south/site" in body


def test_spanish_catalog_translates_the_no_test_sentence(tmp_path, selected_language):
    """The deliberate no-test sentence is translated, not left in English."""
    state = _state_with_two_sites(tmp_path)
    selected_language("es")
    body = _folder_body(tmp_path, state)

    assert "No se aplica ninguna prueba de significación" in body
    assert "unidad de muestreo independiente" in body


def test_kruskal_helpers_are_gone_and_rankdata_stays():
    """The unused inferential helpers are deleted; Spearman still ranks."""
    from polyx.core import stats

    assert not hasattr(stats, "_kruskal_wallis")
    assert not hasattr(stats, "_text_kruskal")
    assert not hasattr(stats, "_chi2_sf")
    assert hasattr(stats, "_rankdata")
    assert hasattr(stats, "_spearman")
