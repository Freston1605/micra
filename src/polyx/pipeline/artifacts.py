"""The agreed artifact layout of one training execution.

Everything a later ticket or a reviewer needs is in one output directory:
resolved configuration, provenance, checkpoints, metrics, report and logs.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from polyx.core.i18n import _


@dataclass(frozen=True)
class ArtifactLayout:
    """Paths of one execution's artifacts, relative to ``root``."""

    root: Path

    def create(self) -> None:
        """Create every directory the execution writes into."""
        self.checkpoints.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    @property
    def config(self) -> Path:
        """The execution configuration the run was started with, paths included.

        Written once, before the fit begins, so the declared inputs can be read
        back without the source tree. The protocol inside it is written on its
        own as ``resolved_protocol``.
        """
        return self.root / "config.yaml"

    @property
    def resolved_protocol(self) -> Path:
        """The training protocol alone, exactly as it was handed to the adapter.

        The fields that decide the fit — epochs, batch, learning rate,
        augmentation, seed and the validation split — split out of ``config``
        so two runs can be compared without reading past the paths.
        """
        return self.root / "resolved_protocol.yaml"

    @property
    def provenance(self) -> Path:
        """The git commit, dataset hashes and dataset audit the execution used.

        Published after the metrics, so the published numbers can be tied to
        the bytes they were computed from. The hashes are the ones measured
        when the dataset was prepared, not the ones an import manifest
        recorded. The initialization weights are not here: they are recorded in
        ``training_state.json`` and ``execution_identity.json``.
        """
        return self.root / "provenance.json"

    @property
    def execution_identity(self) -> Path:
        """The resolved family, weights, protocol and dataset of this execution."""
        return self.root / "execution_identity.json"

    @property
    def training_state(self) -> Path:
        """The published fit record: precision, device, verified weights and stop reason.

        Written immediately before ``metrics`` during publication, so a crash
        between the two leaves the fit facts readable instead of forcing them
        to be inferred from a partial run.
        """
        return self.root / "training_state.json"

    @property
    def progress(self) -> Path:
        """Per-epoch snapshot used to resume an interrupted execution."""
        return self.root / "progress.json"

    @property
    def completion(self) -> Path:
        """Atomic completion record, written after every required artifact."""
        return self.root / "completion.json"

    @property
    def metrics(self) -> Path:
        """The final metrics of the kept epoch, including the selection value.

        Computed by re-validating the kept checkpoint rather than copied from
        the last training epoch, so the numbers describe the weights that were
        published.
        """
        return self.root / "metrics.json"

    @property
    def report(self) -> Path:
        """The Markdown report rendered from the published metrics and fit record.

        A readable view of artifacts that already exist; the report adds no
        measurement of its own.
        """
        return self.root / "report.md"

    @property
    def logs_dir(self) -> Path:
        """The directory the run's logs are written to; ``create`` makes it."""
        return self.root / "logs"

    @property
    def checkpoints(self) -> Path:
        """The directory holding every checkpoint of the run; ``create`` makes it."""
        return self.root / "checkpoints"

    @property
    def training_log(self) -> Path:
        """The append-only event log of the run, inside ``logs_dir``.

        Lines are appended, never rewritten, so a resumed execution keeps the
        record of the attempts before it.
        """
        return self.logs_dir / "training.log"

    @property
    def best_checkpoint(self) -> Path:
        """The kept weights, exported by the family after the kept epoch is re-validated.

        The file is in the family's own format: the Ultralytics adapters write
        their own checkpoint and Mask R-CNN a marked payload, so a later reader
        loads it without the training code.
        """
        return self.checkpoints / "best.pt"

    @property
    def lightning_checkpoints(self) -> Path:
        """Where Lightning writes its own checkpoints and the resume point."""
        return self.checkpoints / "lightning"

    def native_checkpoint(self, epoch: int) -> Path:
        """The family-native export of one epoch's weights."""
        return self.checkpoints / f"epoch_{epoch:03d}.pt"

    @property
    def publication_snapshot(self) -> Path:
        """Scratch native export used while re-validating the kept weights.

        A framework that predicts from a file needs one file to point at during
        the publication validation. It is removed once ``best.pt`` is written.
        """
        return self.checkpoints / ".validation.pt"

    @property
    def sweep_config(self) -> Path:
        """Resolved sweeper configuration, including the declared space."""
        return self.root / "sweep_config.yaml"

    @property
    def sweep_best(self) -> Path:
        """Best configuration and with-class value of the whole study."""
        return self.root / "sweep_best.json"


def write_yaml(data: dict, path: Path) -> None:
    """Write a YAML artifact with stable key order."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def write_json(data: dict, path: Path) -> None:
    """Publish a JSON artifact in one rename, never as a half-written file.

    Every saved artifact is a resume or review contract. A killed process must
    leave either the previous complete file or the new one, never truncated
    JSON that only looks valid until the next reader arrives.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
    descriptor, temporary = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def write_json_atomic(data: dict, path: Path) -> None:
    """Backward-compatible alias for the one atomic JSON writer."""
    write_json(data, path)


def append_log(path: Path, message: str) -> None:
    """Append one plain-text log line."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(message.rstrip("\n") + "\n")


def report_figures(figures: dict, task: str | None) -> Iterator[tuple[str, str, str]]:
    """Render shared AP with explicit geometry, including historical figures."""
    aliases = {"mAP50", "mAP50-95", "AP50"}
    for key, figure in figures.items():
        name = key
        if key in aliases:
            currency = {"detect": "box", "segment": "mask"}.get(task)
            if currency is None and f"mask_{key}" in figures:
                currency = "mask"  # Historical shared segmentation wrote both keys.
            explicit = f"{currency}_{key}"
            if currency is None or (
                explicit in figures and figures[explicit]["value"] != figure["value"]
            ):
                name = _("%(metric)s (legacy/unknown)") % {"metric": key}
            elif explicit in figures:
                continue
            else:
                name = explicit
        value = figure["value"]
        yield name, f"{value:.6f}" if value is not None else _("Unavailable"), figure["criterion"]


def write_report(
    path: Path,
    metrics: dict,
    training_state: dict,
    config: dict,
) -> None:
    """Human-readable summary; every figure keeps the criterion beside it."""
    lines = [
        f"# {_('Training execution report')}",
        "",
        f"- {_('Family')}: {config['family']['name']}",
        f"- {_('Backend')}: {config['backend']['name']}",
        f"- {_('Selection metric')}: {metrics['selection']['metric']}",
        "",
        f"## {_('Figures')}",
        "",
    ]
    task = metrics.get("task")
    for name, value, criterion in report_figures(metrics["figures"], task):
        lines.append(f"- {name}: {value} — {criterion}")
    if metrics.get("per_class"):
        lines.extend(["", f"## {_('Per class')}", ""])
        for class_name, class_figures in metrics["per_class"].items():
            for name, value, criterion in report_figures(class_figures, task):
                lines.append(f"- {class_name} / {name}: {value} — {criterion}")
    lines.extend(["", f"## {_('Early stopping')}", ""])
    stopping = training_state["early_stopping"]
    lines.extend(
        f"- {key}: {stopping[key]}"
        for key in ("monitor", "mode", "patience", "min_delta", "best_epoch", "stopped_early")
    )
    lines.append("")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def artifact_manifest(layout: ArtifactLayout) -> dict[str, Any]:
    """Names of the artifacts that must exist after a successful execution."""
    return {
        "config": str(layout.config),
        "resolved_protocol": str(layout.resolved_protocol),
        "provenance": str(layout.provenance),
        "execution_identity": str(layout.execution_identity),
        "training_state": str(layout.training_state),
        "progress": str(layout.progress),
        "metrics": str(layout.metrics),
        "report": str(layout.report),
        "training_log": str(layout.training_log),
        "best_checkpoint": str(layout.best_checkpoint),
    }
