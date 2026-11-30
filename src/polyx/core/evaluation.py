"""Headless evaluation engine for Poly-X models (no Qt).

Wraps Ultralytics validation behind a plain-Python API and writes a JSON
report with box and mask AP and box precision/recall. The metric-extraction half is a
pure function on the Ultralytics result object so it can be unit-tested
without loading a model.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class EvalConfig:
    """The inputs of one Ultralytics validation run.

    ``weights`` and ``data_yaml`` are required; the rest carry the defaults the
    evaluator applies when nothing is configured. A ``device`` of ``None``
    leaves the choice to Ultralytics, which picks CUDA when it is available.
    ``extra`` is merged into the ``val`` keyword arguments after the named
    fields, so it can override any of them.
    """

    weights: str
    data_yaml: str
    split: str = "val"
    imgsz: int = 640
    batch: int = 16
    device: str | None = None  # None = let Ultralytics auto-select
    iou: float = 0.5
    extra: dict = field(default_factory=dict)


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _class_rows(head: Any, fields: dict[str, str], names: dict) -> dict[int, dict]:
    arrays = {key: getattr(head, attr, None) for key, attr in fields.items()}
    arrays = {key: list(values) if values is not None else [] for key, values in arrays.items()}
    classes = getattr(head, "ap_class_index", None)
    if classes is None:
        classes = getattr(head, "ap_class", None)
    if classes is None:
        # Dense alignment is safe only when the arrays cover the named classes.
        classes = range(max(map(len, arrays.values())))
        if set(classes) != names.keys():
            return {}
    return {
        int(category): {
            key: _number(values[index]) if index < len(values) else None
            for key, values in arrays.items()
        }
        for index, category in enumerate(classes)
    }


def _metrics_from_results(results: Any, names: dict) -> dict:
    """Extract Ultralytics-native box and mask AP with independent class indices."""
    box = getattr(results, "box", None)
    mask = getattr(results, "seg", None)
    metrics = {
        "evaluator": "ultralytics_native",
        "ap_revision": 1,
        "box_mAP50": _number(getattr(box, "map50", None)),
        "box_mAP50-95": _number(getattr(box, "map", None)),
        "mask_mAP50": _number(getattr(mask, "map50", None)),
        "mask_mAP50-95": _number(getattr(mask, "map", None)),
        "precision": _number(getattr(box, "mp", None)),
        "recall": _number(getattr(box, "mr", None)),
        "names": {str(key): str(value) for key, value in names.items()},
    }
    metrics["mAP50"] = metrics["box_mAP50"]
    metrics["mAP50-95"] = metrics["box_mAP50-95"]

    box_fields = {"precision": "p", "recall": "r", "box_AP50": "ap50", "box_AP50-95": "ap"}
    mask_fields = {"mask_AP50": "ap50", "mask_AP50-95": "ap"}
    box_rows = _class_rows(box, box_fields, names)
    mask_rows = _class_rows(mask, mask_fields, names)
    empty = dict.fromkeys(box_fields | mask_fields)
    per_class = {}
    for category in sorted(box_rows.keys() | mask_rows.keys()):
        row = empty | box_rows.get(category, {}) | mask_rows.get(category, {})
        row["AP50"] = row["box_AP50"]
        per_class[str(names.get(category, category))] = row
    metrics["per_class"] = per_class
    return metrics


def evaluate(cfg: EvalConfig, on_log: Any | None = None) -> dict:
    """Run Ultralytics validation and return a metrics dict."""
    try:
        from ultralytics import YOLO
    except Exception as exc:  # pragma: no cover - import guard
        raise RuntimeError(f"Ultralytics unavailable: {exc}") from exc

    if on_log:
        on_log(f"[eval] loading: {cfg.weights}")
    model = YOLO(cfg.weights)
    kwargs = {
        "data": cfg.data_yaml,
        "split": cfg.split,
        "imgsz": cfg.imgsz,
        "batch": cfg.batch,
        "iou": cfg.iou,
    }
    # Ultralytics chooses CUDA when available when device is not forced.
    if cfg.device:
        kwargs["device"] = cfg.device
    kwargs.update(cfg.extra or {})
    results = model.val(**kwargs)

    names = getattr(results, "names", {}) or getattr(model, "names", {}) or {}
    return _metrics_from_results(results, names)


def write_report(metrics: dict, path: Path) -> None:
    """Persist the metrics dict as formatted JSON, creating parents."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


__all__ = ["EvalConfig", "_metrics_from_results", "evaluate", "write_report"]
