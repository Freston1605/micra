"""Detector state shared by all the pages.

Inherits from QObject to emit signals when it changes (the pages subscribe).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from polyx.core.detect import DetectionSource
from polyx.core.detection_run import (
    CalibrationPolicy,
    ImageResult,
    ModelInfo,
    RunParams,
    RunResult,
    generated_alias,
)
from polyx.core.measure.calibration import Calibration

# Compatibility name used by the pages and by old headless folder readers.
InferenceParams = RunParams


# ────────────────────────────────────────────────────────────────────
@dataclass
class ModelSlot(ModelInfo):
    """A model slot in the `Modelos` tab (up to 3): metadata plus its backend."""

    loaded: DetectionSource | None = None


# ────────────────────────────────────────────────────────────────────
class DetectorState(QObject):
    """Global state of the Detector. The pages read/write here."""

    # Signals
    models_changed = Signal()
    images_changed = Signal()
    params_changed = Signal()
    run_progress = Signal(int, int, str)  # done, total, last_image
    run_started = Signal()
    run_finished = Signal()
    run_image_done = Signal(int, object)  # dense model index, ImageResult
    run_aborted = Signal()
    run_failed = Signal()

    def __init__(self):
        super().__init__()
        self.model_slots: list[ModelSlot] = [
            ModelSlot(alias=generated_alias(i), alias_generated=True) for i in range(3)
        ]
        self.images: list[Path] = []
        self.gt_folder: Path | None = None
        # Image currently open in the Manual GT page. Kept in the state so a
        # language change can rebuild the page without moving the user away
        # from the annotation they were working on.
        self.gt_image: Path | None = None
        self.params = InferenceParams()
        # Calibration has one owner and it is not RunParams: the pages edit
        # this policy, the runner hands it to the engine and the run records
        # the effective per-photo values it produced.
        self.calibration = CalibrationPolicy()
        # results[dense_model_idx] -> List[ImageResult]. The key is the engine's
        # dense active-model index (0..N-1); the run's model list is the
        # authority for the labels, so a later Models-tab change cannot relabel
        # results already produced.
        self.results: dict[int, list[ImageResult]] = {}
        # The canonical run record backing this GUI state, once a run exists.
        # Calibration has one owner and it is that record: the effective scale
        # of each photo lives in ``run_result.calibrations``, keyed by path.
        self.run_result: RunResult | None = None
        # Run-start snapshot of the active models in dense order. It labels the
        # results of a run that ended before publishing a record, without
        # reading the mutable Models-tab slots.
        self.model_snapshot: list[ModelInfo] = []
        # Review verdicts are GUI state, keyed by dense model index and image.
        self.verdicts: dict[tuple[int, Path], str] = {}
        # run timestamp/folder
        self.run_dir: Path | None = None
        self._running = False
        self._abort = False

    # ── helpers ──
    def active_models(self) -> list[ModelSlot]:
        """The model slots that carry a weights path, in Models-tab order.

        A slot without a path is an empty position the user never filled, so it
        is left out; the surviving slots keep their relative order, which is the
        dense index the results and the run record are keyed by.
        """
        return [s for s in self.model_slots if s.path is not None]

    def record_run_models(self, slots: list[ModelSlot]) -> None:
        """Freeze the active models in dense order for this run's labels.

        Each slot is copied into a :class:`ModelInfo` value: the snapshot must
        not follow a later Models-tab edit, and it must outlive a failure that
        never publishes a run record.
        """
        self.model_snapshot = [
            ModelInfo(
                alias=slot.alias,
                alias_generated=slot.alias_generated,
                path=slot.path,
                model_type=slot.model_type,
                names=dict(slot.names or {}),
                sha256=slot.sha256,
            )
            for slot in slots
        ]

    def model_at(self, dense_idx: int) -> ModelInfo:
        """The model that produced the results filed under ``dense_idx``.

        Resolution order: the published run record, the run-start snapshot,
        then the current slot at the same index for a state built by hand. The
        record keeps the run's active models in dense order, so changing the
        Models tab afterwards does not relabel results already produced; the
        snapshot covers a partial run that ended without publishing a record.
        A dense key with no matching slot reads as its generated placeholder
        instead of crashing the page.
        """
        run = self.run_result
        if run is not None and 0 <= dense_idx < len(run.models):
            return run.models[dense_idx]
        if 0 <= dense_idx < len(self.model_snapshot):
            return self.model_snapshot[dense_idx]
        if 0 <= dense_idx < len(self.model_slots):
            return self.model_slots[dense_idx]
        return ModelInfo(alias=generated_alias(dense_idx), alias_generated=True)

    def calibration_for(self, image: Path) -> Calibration | None:
        """The scale the run recorded for ``image``, or ``None`` when it cannot tell.

        Delegates to the run so the GUI keeps the run's guarantee: exact path
        first, a basename only when it is unique, and ``None`` instead of
        another photo's scale when two folders hold the same filename.
        """
        return self.run_result.calibration_for(image) if self.run_result else None

    def set_verdict(self, model_idx: int, image_path: Path, verdict: str | None) -> None:
        """Store (or clear) the review verdict of one image for one model."""
        key = (model_idx, Path(image_path))
        if verdict is None:
            self.verdicts.pop(key, None)
        else:
            self.verdicts[key] = verdict

    def verdict_for(self, model_idx: int, image_path: Path) -> str | None:
        """The stored review verdict, or ``None`` when still unreviewed."""
        return self.verdicts.get((model_idx, Path(image_path)))

    def has_gt(self) -> bool:
        """Does any image have GT?"""
        for r_list in self.results.values():  # noqa: SIM110
            if any(r.has_gt for r in r_list):
                return True
        return False

    def is_running(self) -> bool:
        """Checks whether a detection run is in progress.

        The Execute page refuses a second run with it and keeps Start disabled
        and Stop enabled while it is set. The flag is owned by the Execute
        page, which sets it around the runner. Nothing consults it to decide
        whether a window close may proceed: the detector window has no close
        guard.
        """
        return self._running

    def set_running(self, v: bool):
        """Records whether a detection run is in progress.

        The Execute page sets it to ``True`` before starting the runner and back
        to ``False`` on each of the signals that end a run. It only stores the
        flag; it does not touch the results or the abort flag.
        """
        self._running = v

    def request_abort(self):
        """Asks the next run check to stop, without ending the run by itself.

        The Execute page calls this from the stop button. The flag stays set
        until ``consume_abort`` reads it, so a click that lands between two
        image checks is not lost.
        """
        self._abort = True

    def consume_abort(self) -> bool:
        """Returns whether an abort was requested and clears the flag.

        The runner passes this method to the engine as ``should_abort``, which
        calls it between images; reading and clearing in one step means the
        request is honoured exactly once and a later run does not inherit it.
        """
        a = self._abort
        self._abort = False
        return a

    def reset_results(self):
        """Forgets the results, the run record and the review verdicts of the last run.

        The runner calls it before starting a new run so the pages cannot show
        leftovers from a previous one. The abort flag and the running flag are
        left alone: both belong to the run lifecycle rather than to its output.
        """
        self.results = {}
        self.run_result = None
        self.model_snapshot = []
        self.verdicts = {}
        self.run_dir = None
