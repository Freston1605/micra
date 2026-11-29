"""AP geometry, native class alignment and evaluation presentation."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from polyx.core.evaluation import _metrics_from_results
from polyx.pipeline.evaluation import SharedEvaluator


def test_shared_ap_scores_equal_boxes_with_disjoint_masks():
    box = {"image_id": 1, "category_id": 4, "bbox": [0, 0, 8, 8]}
    mask = np.eye(8, dtype=bool)
    truth = {
        "images": [{"id": 1, "width": 8, "height": 8}],
        "annotations": [{**box, "mask": mask}],
        "categories": [{"id": 4, "name": "PET"}],
    }
    prediction = {**box, "score": 0.9, "mask": np.fliplr(mask)}
    result = SharedEvaluator(truth, task="segment").evaluate([prediction])
    figures = result["figures"]
    for suffix in ("50", "50-95"):
        assert figures[f"box_mAP{suffix}"]["value"] == 1.0
        assert figures[f"mask_mAP{suffix}"]["value"] == 0.0
        assert figures[f"mAP{suffix}"]["value"] == 0.0
        assert result["per_class"]["PET"][f"box_AP{suffix}"]["value"] == 1.0
        assert result["per_class"]["PET"][f"mask_AP{suffix}"]["value"] == 0.0
    assert result["selection"] == {
        "metric": "with_class_score",
        "criterion": (
            "with-class operating-point F1 (confidence >= 0.25, mask IoU >= 0.50), "
            "class-aware, real-domain validation split 'val' (category id must match)"
        ),
        "criterion_name": "with_class",
        "value": 0.0,
        "confidence_threshold": 0.25,
        "iou_threshold": 0.5,
    }
    assert figures["localisation_score"]["value"] == 0.0
    assert SharedEvaluator(truth).evaluate([prediction])["figures"]["mask_mAP50"]["value"] is None
    assert (
        SharedEvaluator(truth, task="segment").evaluate([])["figures"]["mask_mAP50"]["value"] == 0
    )


def _native_results():
    return SimpleNamespace(
        box=SimpleNamespace(
            map50=0.9,
            map=0.7,
            mp=0.8,
            mr=0.6,
            p=[0.8, 0.4],
            r=[0.6, 0.3],
            ap50=[0.9, 0.5],
            ap=[0.7, 0.2],
            ap_class_index=np.array([0, 5]),
        ),
        seg=SimpleNamespace(
            map50=0.1,
            map=0.0,
            ap50=[0.1],
            ap=[0.0],
            ap_class_index=np.array([5]),
        ),
    )


def test_native_ap_uses_independent_class_indices():
    results = _native_results()
    metrics = _metrics_from_results(results, {0: "PET", 5: "PP"})
    assert metrics["evaluator"] == "ultralytics_native"
    assert metrics["box_mAP50"] == metrics["mAP50"] == 0.9
    assert metrics["mask_mAP50"] == 0.1
    assert metrics["mask_mAP50-95"] == 0.0
    assert metrics["per_class"]["PET"]["mask_AP50"] is None
    assert metrics["per_class"]["PP"]["mask_AP50"] == 0.1
    assert metrics["per_class"]["PP"]["box_AP50-95"] == 0.2
    assert _metrics_from_results(SimpleNamespace(box=results.box), {})["mask_mAP50"] is None


def test_cli_prints_native_box_and_mask_ap(monkeypatch, tmp_path, capsys, selected_language):
    from polyx.cli import eval as cli

    selected_language("en")
    monkeypatch.setattr(
        cli, "evaluate", lambda *args, **kwargs: _metrics_from_results(_native_results(), {})
    )
    output = tmp_path / "metrics.json"
    assert cli.main(["--weights", "dummy.pt", "--data", "dummy.yaml", "--output", str(output)]) == 0
    stdout = capsys.readouterr().out
    assert "Box mAP50: 0.9" in stdout
    assert "Mask mAP50–95: 0.0" in stdout
    assert json.loads(output.read_text())["mask_mAP50-95"] == 0.0


@pytest.mark.parametrize(
    ("task", "named", "label"),
    [
        ("segment", True, "mask_mAP50"),
        ("detect", False, "box_mAP50"),
        (None, False, "mAP50 (legacy/unknown)"),
    ],
)
def test_shared_report_labels_historical_ap(tmp_path, selected_language, task, named, label):
    from polyx.pipeline.artifacts import write_report

    selected_language("en")
    figure = {"value": 0.0, "criterion": "Historical AP"}
    figures = {"mAP50": figure}
    if named:
        figures["mask_mAP50"] = figure
    metrics = {"selection": {"metric": "with_class_score"}, "figures": figures}
    if task:
        metrics["task"] = task
    state = {
        "early_stopping": dict.fromkeys(
            ("monitor", "mode", "patience", "min_delta", "best_epoch", "stopped_early")
        )
    }
    path = tmp_path / "report.md"
    write_report(path, metrics, state, {"family": {"name": "fake"}, "backend": {"name": "local"}})
    report = path.read_text()
    assert f"- {label}: 0.000000" in report
    assert report.count("Historical AP") == 1


def test_gui_displays_zero_and_unavailable_native_ap(qapp):
    from polyx.gui.trainer.pages.evaluate import EvaluatePage
    from polyx.gui.trainer.state import TrainerState

    page = EvaluatePage(TrainerState())
    page._on_metrics(_metrics_from_results(_native_results(), {}))
    assert page.kpi_mask_map95.lbl_value.text() == "0.000"
    page._on_metrics(_metrics_from_results(SimpleNamespace(box=_native_results().box), {}))
    assert page.kpi_mask_map95.lbl_value.text() == "—"
    page.close()


def test_native_unindexed_sparse_rows_are_unavailable():
    results = _native_results()
    del results.seg.ap_class_index
    metrics = _metrics_from_results(results, {0: "PET", 5: "PP"})
    assert metrics["mask_mAP50"] == 0.1
    assert metrics["per_class"]["PET"]["mask_AP50"] is None
    assert metrics["per_class"]["PP"]["mask_AP50"] is None
