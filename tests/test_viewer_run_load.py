"""The Viewer reopens saved predictions through the canonical ``load_run`` seam.

The Viewer is a thin renderer of the ``RunResult`` that ``load_run`` returns:
the run folder's layout and manifest rules belong to the core, and these tests
observe the public ``_run_load`` action over complete runs written by
``RunWriter`` rather than a private label-listing helper.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox  # noqa: E402

from polyx.core.annotate import Triptych  # noqa: E402
from polyx.core.detect.protocol import Instance  # noqa: E402
from polyx.core.detection_run import ImageResult, ModelInfo, RunResult  # noqa: E402
from polyx.core.detection_run.writer import RunWriter  # noqa: E402
from polyx.gui.viewer.window import ViewerWindow  # noqa: E402
from tests.conftest import write_image  # noqa: E402


def _detection(name: str, x: float) -> Instance:
    return Instance(
        class_id=0,
        class_name=name,
        conf=0.9,
        x1=x,
        y1=10.0,
        x2=x + 10.0,
        y2=20.0,
    )


def _write_run(
    run_dir: Path,
    images: list[Path],
    models: list[ModelInfo],
    predictions: dict[int, list[list[Instance]]],
) -> Path:
    """Write a complete canonical run through ``RunWriter`` and return its folder."""
    results = {
        model_idx: [
            ImageResult(image_path=image, model_idx=model_idx, predictions=list(dets))
            for image, dets in zip(images, rows, strict=True)
        ]
        for model_idx, rows in predictions.items()
    }
    result = RunResult(run_dir=run_dir, images=images, models=models, results=results)
    writer = RunWriter(run_dir, result)
    view = np.zeros((40, 40, 3), dtype=np.uint8)
    for rows in results.values():
        for image_result in rows:
            writer.record_result(
                image_result,
                None,
                Triptych(pred=view, gt=None, combined=view),
                images.index(image_result.image_path),
                40,
                40,
            )
    writer.finish()
    return run_dir


def _window_with(photo: Path) -> ViewerWindow:
    window = ViewerWindow()
    window.state.images = [photo]
    window.state.current_idx = 0
    return window


def _choose(monkeypatch: pytest.MonkeyPatch, run_dir: Path) -> None:
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(run_dir))


def test_viewer_run_load_publishes_the_canonical_run_predictions(
    qapp, tmp_path, monkeypatch, selected_language
):
    selected_language("en")
    photo = write_image(tmp_path / "photos" / "plate.png")
    run_dir = _write_run(
        tmp_path / "runs" / "detect_20260101",
        [photo],
        [ModelInfo(alias="best", names={0: "PET", 1: "PP"})],
        {0: [[_detection("PET", 10.0), _detection("PP", 20.0)]]},
    )
    _choose(monkeypatch, run_dir)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: pytest.fail("warning dialog"))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: pytest.fail("info dialog"))
    monkeypatch.setattr(QInputDialog, "getItem", lambda *a, **k: pytest.fail("model chooser"))

    emitted: list[list[Instance]] = []
    window = _window_with(photo)
    window.state.detections_changed.connect(lambda dets: emitted.append(list(dets)))
    try:
        window._run_load()
    finally:
        window.close()

    assert [det.class_name for det in window.state.detections] == ["PET", "PP"]
    assert len(emitted) == 1
    assert [det.class_name for det in emitted[0]] == ["PET", "PP"]
    assert window.lbl_status.text() == "● 2 predictions loaded from detect_20260101"


def test_viewer_run_load_chooser_uses_the_model_display_names(
    qapp, tmp_path, monkeypatch, selected_language
):
    selected_language("en")
    photo = write_image(tmp_path / "photos" / "plate.png")
    run_dir = _write_run(
        tmp_path / "runs" / "detect_20260101",
        [photo],
        [
            ModelInfo(alias="best", names={0: "PET"}),
            ModelInfo(alias="model_2", alias_generated=True, names={0: "PP", 1: "LDPE"}),
        ],
        {
            0: [[_detection("PET", 10.0)]],
            1: [[_detection("PP", 10.0), _detection("LDPE", 20.0)]],
        },
    )
    _choose(monkeypatch, run_dir)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: pytest.fail("warning dialog"))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: pytest.fail("info dialog"))
    options: list[list[str]] = []

    def choose(_parent, _title, _label, items, _current, _editable):
        options.append(list(items))
        return "Model 2", True

    monkeypatch.setattr(QInputDialog, "getItem", choose)

    window = _window_with(photo)
    try:
        window._run_load()
    finally:
        window.close()

    assert options == [["best", "Model 2"]]
    assert [det.class_name for det in window.state.detections] == ["PP", "LDPE"]


def test_viewer_run_load_cancelling_the_chooser_loads_nothing(
    qapp, tmp_path, monkeypatch, selected_language
):
    selected_language("en")
    photo = write_image(tmp_path / "photos" / "plate.png")
    run_dir = _write_run(
        tmp_path / "runs" / "detect_20260101",
        [photo],
        [ModelInfo(alias="best"), ModelInfo(alias="other")],
        {0: [[_detection("PET", 10.0)]], 1: [[_detection("PP", 10.0)]]},
    )
    _choose(monkeypatch, run_dir)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: pytest.fail("warning dialog"))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: pytest.fail("info dialog"))
    monkeypatch.setattr(QInputDialog, "getItem", lambda *a, **k: ("", False))

    window = _window_with(photo)
    try:
        window._run_load()
    finally:
        window.close()

    assert window.state.detections == []


def test_viewer_run_load_matches_a_moved_photo_by_unique_basename(
    qapp, tmp_path, monkeypatch, selected_language
):
    selected_language("en")
    original = write_image(tmp_path / "photos" / "plate.png")
    run_dir = _write_run(
        tmp_path / "runs" / "detect_20260101",
        [original],
        [ModelInfo(alias="best")],
        {0: [[_detection("PET", 10.0)]]},
    )
    moved = tmp_path / "moved" / "plate.png"
    moved.parent.mkdir(parents=True)
    original.rename(moved)
    _choose(monkeypatch, run_dir)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: pytest.fail("warning dialog"))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: pytest.fail("info dialog"))

    window = _window_with(moved)
    try:
        window._run_load()
    finally:
        window.close()

    assert [det.class_name for det in window.state.detections] == ["PET"]


def test_viewer_run_load_refuses_an_ambiguous_basename_match(
    qapp, tmp_path, monkeypatch, selected_language
):
    selected_language("en")
    first = write_image(tmp_path / "first" / "plate.png")
    second = write_image(tmp_path / "second" / "plate.png")
    run_dir = _write_run(
        tmp_path / "runs" / "detect_20260101",
        [first, second],
        [ModelInfo(alias="best")],
        {0: [[_detection("PET", 10.0)], [_detection("PP", 10.0)]]},
    )
    elsewhere = write_image(tmp_path / "elsewhere" / "plate.png")
    _choose(monkeypatch, run_dir)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: pytest.fail("warning dialog"))
    infos: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, title, text: infos.append((str(title), str(text))),
    )

    window = _window_with(elsewhere)
    try:
        window._run_load()
    finally:
        window.close()

    assert window.state.detections == []
    assert infos
    assert infos[0][0] == "No predictions"
    assert "plate.png" in infos[0][1]


def test_viewer_run_load_reports_no_match_when_the_run_lacks_the_photo(
    qapp, tmp_path, monkeypatch, selected_language
):
    selected_language("en")
    other = write_image(tmp_path / "photos" / "other.png")
    photo = write_image(tmp_path / "photos" / "plate.png")
    run_dir = _write_run(
        tmp_path / "runs" / "detect_20260101",
        [other],
        [ModelInfo(alias="best")],
        {0: [[_detection("PET", 10.0)]]},
    )
    _choose(monkeypatch, run_dir)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: pytest.fail("warning dialog"))
    infos: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, title, text: infos.append((str(title), str(text))),
    )

    window = _window_with(photo)
    try:
        window._run_load()
    finally:
        window.close()

    assert window.state.detections == []
    assert infos
    assert infos[0][0] == "No predictions"
    assert "no predictions for plate.png" in infos[0][1]


def test_viewer_run_load_reports_a_matching_row_with_no_predictions(
    qapp, tmp_path, monkeypatch, selected_language
):
    selected_language("en")
    photo = write_image(tmp_path / "photos" / "plate.png")
    run_dir = _write_run(
        tmp_path / "runs" / "detect_20260101",
        [photo],
        [ModelInfo(alias="best")],
        {0: [[]]},
    )
    _choose(monkeypatch, run_dir)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: pytest.fail("warning dialog"))
    infos: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, title, text: infos.append((str(title), str(text))),
    )

    window = _window_with(photo)
    try:
        window._run_load()
    finally:
        window.close()

    assert window.state.detections == []
    assert infos == [("No predictions", "That photo had no detections in this run.")]
