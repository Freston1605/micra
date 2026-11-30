"""Headless evaluation CLI for Poly-X models.

Usage:
    polyx-eval --weights best.pt --data data.yaml --split val --output metrics.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from polyx.core.evaluation import EvalConfig, evaluate, write_report
from polyx.core.i18n import _


def main(argv: list[str] | None = None) -> int:
    """Evaluates one model on a dataset split and writes the metrics to ``--output``.

    The engine's log lines are printed as they arrive. Afterwards the file is
    written and the four box and mask mAP figures are printed, ``Unavailable``
    for a model without that head. Any exception from the evaluation is printed
    on stderr and returns 1 instead of raising through the CLI.
    """
    p = argparse.ArgumentParser(description=_("Evaluate a MICRA YOLO model (headless)"))
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True, dest="data_yaml")
    p.add_argument("--split", default="val")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument(
        "--device",
        default=None,
        help=_("'cpu', a CUDA index, or empty = auto-select (default: auto)"),
    )
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--output", default="metrics.json")
    args = p.parse_args(argv)

    cfg = EvalConfig(
        weights=args.weights,
        data_yaml=args.data_yaml,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        iou=args.iou,
    )

    def on_log(msg):
        print(msg, flush=True)

    try:
        metrics = evaluate(cfg, on_log=on_log)
    except Exception as exc:  # noqa: BLE001
        print(_("ERROR: %(error)s") % {"error": exc}, file=sys.stderr)
        return 1
    out = Path(args.output)
    write_report(metrics, out)
    print(_("WROTE: %(path)s") % {"path": out})
    print(_("Ultralytics validation"))
    for key, label in (
        ("box_mAP50", _("Box mAP50")),
        ("box_mAP50-95", _("Box mAP50–95")),
        ("mask_mAP50", _("Mask mAP50")),
        ("mask_mAP50-95", _("Mask mAP50–95")),
    ):
        value = metrics[key]
        print(
            _("%(metric)s: %(value)s")
            % {
                "metric": label,
                "value": value if value is not None else _("Unavailable"),
            }
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
