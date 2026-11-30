"""The report consumes the canonical ``RunResult`` (ticket #63).

``generate_report`` speaks the core model vocabulary: the active models come
from ``run.models`` in dense engine order and the per-image results from
``run.results``. The GUI report page forwards its current ``run_result``, and
only a completed or aborted run is reportable. The full-report CLI path uses
the same seam; its end-to-end test lives in ``tests/test_cli_detect.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from polyx.core.detect.protocol import Instance
from polyx.core.detection_run import ImageResult, ModelInfo, RunParams, RunResult, RunStatus
from polyx.core.measure.calibration import ORIGIN_MANUAL, Calibration


def make_run(
    tmp_path: Path,
    *,
    status: RunStatus | str = RunStatus.COMPLETED,
    alias: str = "best",
) -> RunResult:
    """One image, one active model, no ground truth: the smallest real run."""
    image = tmp_path / "photos" / "plate1.png"
    image.parent.mkdir(parents=True, exist_ok=True)
    image.write_bytes(b"not-read-by-the-summary-section")
    detection = Instance(
        class_id=0,
        class_name="PET",
        conf=0.9,
        x1=20.0,
        y1=20.0,
        x2=60.0,
        y2=60.0,
    )
    return RunResult(
        run_dir=tmp_path / "run",
        images=[image],
        models=[
            ModelInfo(
                alias=alias,
                path=tmp_path / f"{alias}.pt",
                names={0: "PET"},
            )
        ],
        params=RunParams(conf=0.3),
        calibrations={image: Calibration(um_por_px=2.0, origin=ORIGIN_MANUAL)},
        results={
            0: [
                ImageResult(
                    image_path=image,
                    model_idx=0,
                    predictions=[detection],
                )
            ]
        },
        status=status,
    )


def test_generate_report_accepts_a_run_result(tmp_path):
    """The canonical result is the report's input, model list included."""
    from polyx.gui.report_html import generate_report

    run = make_run(tmp_path)
    output = generate_report(run, tmp_path / "report.html", sections=["summary", "methods"])

    html = output.read_text(encoding="utf-8")
    assert "best" in html
    assert "PET" in html


def test_manual_calibration_report_does_not_claim_the_dish_was_measured(tmp_path):
    """A hand-entered scale must not be described as a Petri-dish fit."""
    from polyx.gui.report_html import generate_report

    run = make_run(tmp_path)
    html = generate_report(run, tmp_path / "report.html", sections=["calibration"]).read_text(
        encoding="utf-8"
    )

    assert "introdujo a mano" in html
    assert "diámetro externo nominal de la placa Petri" not in html


@pytest.mark.parametrize("status", [RunStatus.COMPLETED, RunStatus.ABORTED])
def test_completed_and_aborted_runs_are_reportable(tmp_path, status):
    """A partial aborted run is still a real run with results to report."""
    from polyx.gui.report_html import generate_report

    run = make_run(tmp_path, status=status)
    assert generate_report(run, tmp_path / "report.html", sections=["summary"]).is_file()


def test_failed_runs_are_reportable_but_visibly_marked_as_partial(tmp_path):
    """Restore the old ability to report a failed batch without hiding the failure."""
    from polyx.gui.report_html import generate_report

    run = make_run(tmp_path, status=RunStatus.FAILED)
    run.error = "RuntimeError: inference exploded"
    output = generate_report(run, tmp_path / "report.html", sections=["summary"])

    html = output.read_text(encoding="utf-8")
    assert "failed" in html
    assert "inference exploded" in html
    assert "Incomplete batch" in html or "Lote incompleto" in html


def test_assignable_round_trips_through_detections_csv_and_the_report(tmp_path):
    """Abstention must survive load_run: the report's percentage cannot change."""
    import cv2
    import numpy as np

    from polyx.core.detection_run import (
        CalibrationPolicy,
        ModelSpec,
        RunConfig,
        load_run,
        run_detection,
    )
    from polyx.gui.report_html import generate_report

    image = tmp_path / "photos" / "plate.png"
    image.parent.mkdir(parents=True)
    ok, buffer = cv2.imencode(".png", np.full((160, 160, 3), 18, np.uint8))
    assert ok
    image.write_bytes(buffer.tobytes())

    class LowConfidenceDetector:
        names = {0: "PET"}
        last_imgsz = 640
        last_fallback = False

        def predict_auto(self, image_path, **kwargs):
            return [Instance(class_id=0, class_name="PET", conf=0.2, x1=20, y1=20, x2=60, y2=60)]

    run = run_detection(
        RunConfig(
            images=[image],
            models=[ModelSpec(detector=LowConfidenceDetector(), alias="best")],
            output_dir=tmp_path / "run",
            params=RunParams(measure_shape=False, conf_assignment=0.5),
            calibration=CalibrationPolicy(mode="none"),
        )
    )
    live = generate_report(run, tmp_path / "live.html", sections=["methods"]).read_text("utf-8")
    loaded = load_run(run.run_dir)
    rebuilt = generate_report(loaded, tmp_path / "loaded.html", sections=["methods"]).read_text(
        "utf-8"
    )

    assert "1 / 1 (100.0 %)" in live
    assert "1 / 1 (100.0 %)" in rebuilt
    assert loaded.results[0][0].predictions[0].assignable is False


def test_report_page_forwards_its_current_run_result(qapp, tmp_path, monkeypatch):
    """The GUI page passes ``state.run_result``, not a reconstructed state."""
    pytest.importorskip("PySide6")
    from polyx.gui.detector.pages import report as report_page
    from polyx.gui.detector.state import DetectorState

    run = make_run(tmp_path)
    state = DetectorState()
    state.run_result = run
    # Deliberately empty: the report must not depend on the GUI's real-slot view.
    state.results = {}

    calls: list[RunResult] = []

    def fake_generate(report_run, output_path, **_kwargs):
        calls.append(report_run)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("report", encoding="utf-8")
        return output_path

    monkeypatch.setattr(report_page, "generate_report", fake_generate)
    page = report_page.ReportPage(state)

    page._write_html(tmp_path / "report.html")

    assert calls == [run]


def test_report_page_contents_describe_the_descriptive_size_section(qapp, selected_language):
    """#225: the export page does not promise a test the report no longer runs."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QLabel

    from polyx.gui.detector.pages import report as report_page
    from polyx.gui.detector.state import DetectorState

    selected_language("en")
    page = report_page.ReportPage(DetectorState())
    contents = next(
        label.text()
        for label in page.findChildren(QLabel)
        if "Size by folder and by photo" in label.text()
    )
    page.deleteLater()

    assert "significance test" not in contents
    assert "performs no test of significance" in contents
    assert "independent sampling unit" in contents
    assert "repeat-capture structure" in contents


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (RunStatus.COMPLETED, True),
        (RunStatus.ABORTED, True),
        (RunStatus.FAILED, True),
        (RunStatus.RUNNING, False),
    ],
)
def test_report_page_accepts_every_finished_run(qapp, tmp_path, monkeypatch, status, expected):
    """Completed, aborted and failed batches are reportable; a running one is not."""
    pytest.importorskip("PySide6")
    from polyx.gui.detector.pages import report as report_page
    from polyx.gui.detector.state import DetectorState

    monkeypatch.setattr(report_page.QMessageBox, "warning", lambda *_a, **_k: None)
    state = DetectorState()
    state.results = {}
    state.run_result = make_run(tmp_path, status=status)
    page = report_page.ReportPage(state)

    assert page._check_results() is expected


def test_report_page_refuses_when_there_is_no_run(qapp, monkeypatch):
    pytest.importorskip("PySide6")
    from polyx.gui.detector.pages import report as report_page
    from polyx.gui.detector.state import DetectorState

    monkeypatch.setattr(report_page.QMessageBox, "warning", lambda *_a, **_k: None)
    page = report_page.ReportPage(DetectorState())

    assert page._check_results() is False


def _labelled_run(tmp_path: Path, aliases: list[str]) -> RunResult:
    """A run whose model folders hold the prediction copies the page exports."""
    image = tmp_path / "photos" / "plate1.png"
    image.parent.mkdir(parents=True, exist_ok=True)
    image.write_bytes(b"not-read-by-the-photo-export")
    results: dict[int, list[ImageResult]] = {}
    models: list[ModelInfo] = []
    for index, alias in enumerate(aliases):
        pred = tmp_path / "run" / alias / "0000_plate1_pred.png"
        pred.parent.mkdir(parents=True, exist_ok=True)
        pred.write_bytes(b"prediction")
        models.append(ModelInfo(alias=alias, path=tmp_path / f"{alias}.pt"))
        results[index] = [
            ImageResult(image_path=image, model_idx=index, pred_path=pred),
        ]
    return RunResult(
        run_dir=tmp_path / "run",
        images=[image],
        models=models,
        results=results,
    )


def test_one_model_labelled_photos_have_no_alias_suffix(qapp, tmp_path):
    """A one-model run names the export like the source photo."""
    pytest.importorskip("PySide6")
    from polyx.gui.detector.pages import report as report_page
    from polyx.gui.detector.state import DetectorState

    run = _labelled_run(tmp_path, ["best"])
    state = DetectorState()
    state.run_result = run
    state.results = run.results
    page = report_page.ReportPage(state)

    names = [name for _origin, _folder, name in page._photos_to_export()]

    assert names == ["plate1.png"]


def test_two_model_labelled_photos_keep_the_run_alias_suffix(qapp, tmp_path):
    """Two models stay apart by the run's alias, even after the Models tab moves."""
    pytest.importorskip("PySide6")
    from polyx.gui.detector.pages import report as report_page
    from polyx.gui.detector.state import DetectorState

    run = _labelled_run(tmp_path, ["first", "second"])
    state = DetectorState()
    state.model_slots[0].alias = "slot_a"
    state.model_slots[1].alias = "slot_b"
    state.run_result = run
    state.results = run.results
    page = report_page.ReportPage(state)

    names = [name for _origin, _folder, name in page._photos_to_export()]

    assert names == ["plate1__first.png", "plate1__second.png"]


def test_the_transitional_adapter_and_the_legacy_loader_are_gone():
    """New runs never rebuild GUI state; pre-canonical folders are not read."""
    import polyx.core as core
    import polyx.core.detection_run as detection_run

    assert not hasattr(core, "build_state_from_run")
    assert not hasattr(detection_run, "load_legacy_run")
    assert callable(detection_run.load_run)


@pytest.mark.parametrize("entry_point", ["desktop", "cli"])
def test_report_does_not_deserialize_selected_weights(
    tmp_path, monkeypatch, qapp, selected_language, entry_point
):
    """Exercise both report entry points using only inert weight bytes."""
    from unittest.mock import Mock

    import torch

    from polyx.cli.report import main
    from polyx.core.detection_run.writer import RunWriter
    from polyx.gui.detector.pages.report import ReportPage
    from polyx.gui.detector.state import DetectorState

    selected_language("en")
    run = make_run(tmp_path)
    weight = run.models[0].path
    assert weight is not None
    weight.write_bytes(b"inert placeholder")
    load = Mock(return_value={})
    monkeypatch.setattr(torch, "load", load)
    output = tmp_path / "report.html"

    if entry_point == "desktop":
        state = DetectorState()
        state.run_result = run
        page = ReportPage(state)
        monkeypatch.setattr(page, "_sections_marked", lambda: ["methods"])
        page._write_html(output)
    else:
        RunWriter(run.run_dir, run).finish()
        assert main(["--run", str(run.run_dir), "--output", str(output), "--full-report"]) == 0

    assert "Training metadata unavailable" in output.read_text(encoding="utf-8")
    load.assert_not_called()


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "changed_bytes",
        "recorded_run_digest_mismatch",
        "wrong_checkpoint",
        "legacy",
        "unfinished",
        "malformed_json",
        "duplicate_key",
        "nonstandard_number",
        "unpaired_surrogate",
        "missing_completion",
        "excessive_nesting",
        "malformed_protocol",
        "outside_artifact",
    ],
)
def test_report_training_settings_require_a_matching_completion(
    tmp_path, monkeypatch, selected_language, case
):
    import hashlib
    import json
    from unittest.mock import Mock

    import torch

    from polyx.gui.report import machine
    from polyx.gui.report_html import generate_report

    selected_language("en")
    monkeypatch.setattr(machine, "_team", lambda: [])
    load = Mock(return_value={})
    monkeypatch.setattr(torch, "load", load)
    run = make_run(tmp_path, alias="Selected model")
    root = tmp_path / "execution"
    weight = root / "checkpoints" / "best.pt"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"inert placeholder")
    run.models[0].path = weight
    digest = hashlib.sha256(weight.read_bytes()).hexdigest()
    run.models[0].sha256 = digest
    record = {
        "status": "completed",
        "checkpoint": str(weight),
        "checkpoint_sha256": digest,
        "family": {"name": "yolo_detection"},
        "protocol": {"image_size": 1280, "batch": 8, "epochs": 150, "optimizer": "SGD"},
    }
    if case == "changed_bytes":
        weight.write_bytes(b"different inert placeholder")
    elif case == "recorded_run_digest_mismatch":
        run.models[0].sha256 = "0" * 64
    elif case == "wrong_checkpoint":
        record["checkpoint"] = str(tmp_path / "other" / "checkpoints" / "best.pt")
    elif case == "legacy":
        del record["checkpoint_sha256"]
    elif case == "unfinished":
        record["status"] = "running"
    elif case == "unpaired_surrogate":
        record["family"]["name"] = chr(0xD800)
    elif case == "malformed_protocol":
        record["protocol"]["batch"] = True

    completion = root / "completion.json"
    payload = "{" if case == "malformed_json" else json.dumps(record)
    if case == "duplicate_key":
        payload = payload.replace('"batch": 8', '"batch": 16, "batch": 8')
    elif case == "nonstandard_number":
        payload = payload.replace('"batch": 8', '"batch": 8, "confidence": NaN')
    elif case == "excessive_nesting":
        payload = "[" * 2000 + "0" + "]" * 2000
    if case == "outside_artifact":
        outside = tmp_path / "completion.json"
        outside.write_text(payload, encoding="utf-8")
        completion.symlink_to(outside)
    elif case != "missing_completion":
        completion.write_text(payload, encoding="utf-8")

    html = generate_report(run, tmp_path / "report.html", sections=["methods"]).read_text("utf-8")
    load.assert_not_called()
    label = "<tr><td>Selected model</td>"
    if case == "valid":
        assert label + "<td>yolo_detection</td>" in html
        assert "<td class='r'>1280</td><td class='r'>8</td>" in html
        assert "<td class='r'>150</td><td>SGD</td>" in html
        assert "Training metadata unavailable" not in html
    else:
        assert label + "<td colspan='5'>Training metadata unavailable</td>" in html
        assert "<td>yolo_detection</td>" not in html
