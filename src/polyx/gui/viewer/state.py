"""Viewer state — image, μm/px calibration, detections."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject, QPointF, Signal

from polyx.core.detect.yolo import Detection
from polyx.core.measure.calibration import (
    CircleCalibration,
    LineCalibration,
    circle_calibration,
    line_calibration,
)
from polyx.core.paths import IMAGE_EXTS

# Named refusal that belongs to the collection, not to the geometry: the core
# names every degenerate drawing, and this one says there is no drawing yet.
FAILURE_NOT_ENOUGH_POINTS = "not_enough_points"

# Calibration mode tokens. They are machine values -- they travel on
# ``calib_changed`` and the canvas reads them -- so they stay English; the
# words the user reads are chosen with ``_()`` where they are displayed.
CALIB_MODE_NONE = "none"
CALIB_MODE_LINE = "line"
CALIB_MODE_CIRCLE = "circle"


class ViewerState(QObject):
    """Owns the image list, the current index, the detections and the scale.

    It is the authority the window and the canvas both read: the folder or
    single image being inspected, the ``Detection`` objects of that image in
    image pixels, and the µm/px scale in force. Moving to another image drops
    the detections of the one left behind instead of keeping them against a
    picture they do not belong to.

    The signals are the only way the widgets learn about a change, so a
    mutation that skips one leaves the canvas and the table showing the
    previous image.
    """

    image_loaded = Signal(Path)
    image_cleared = Signal()
    detections_changed = Signal(list)  # List[Detection]
    calib_changed = Signal(float, str)  # um_per_px, mode_name
    calib_pts_changed = Signal(list)  # List[QPointF] in image coords
    calib_ready = Signal()  # enough points collected
    status_changed = Signal(str, str)  # text, color_hex

    def __init__(self):
        super().__init__()
        self.images: list[Path] = []
        self.current_idx: int = -1
        self.um_per_px: float = 0.0
        self.calib_mode: str = CALIB_MODE_NONE  # CALIB_MODE_NONE | _LINE | _CIRCLE
        self._calib_pts: list[QPointF] = []
        self.detections: list[Detection] = []
        self.model = None  # YoloModel, loaded on demand

    # ── Image ────────────────────────────────────────────────
    @property
    def current_image(self) -> Path | None:
        """The image at ``current_idx``, or ``None`` when the list is empty."""
        if 0 <= self.current_idx < len(self.images):
            return self.images[self.current_idx]
        return None

    def load_single(self, path: Path):
        """Shows one image and drops the previous list and its detections.

        The list becomes that single path at index 0. No folder is scanned, so
        a file outside any collection is still viewable, and no calibration is
        touched: the scale belongs to the session, not to the picture.
        """
        self.images = [path]
        self.current_idx = 0
        self.detections = []
        self.image_loaded.emit(path)

    def load_folder(self, folder: Path):
        """Collects the images under the folder, sorted, and shows the first.

        The walk is recursive and matches ``IMAGE_EXTS`` case-insensitively,
        so an upper-case suffix counts. An empty folder leaves the index at -1
        and emits ``image_cleared`` so the canvas and window drop the previous
        image instead of showing a plate that is no longer current.
        """
        imgs = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        self.images = imgs
        self.current_idx = 0 if imgs else -1
        self.detections = []
        if imgs:
            self.image_loaded.emit(imgs[0])
        else:
            self.detections_changed.emit([])
            self.image_cleared.emit()

    def goto(self, idx: int):
        """Moves to the clamped index, clearing the detections of the old image.

        An index outside the list is clamped to its ends rather than refused,
        so paging past the last image is harmless. Asking for the index that
        is already current does nothing: re-emitting ``image_loaded`` would
        refit the canvas and throw away the zoom.
        """
        if not self.images:
            return
        idx = max(0, min(idx, len(self.images) - 1))
        if idx == self.current_idx:
            return
        self.current_idx = idx
        self.detections = []
        self.detections_changed.emit([])
        self.image_loaded.emit(self.images[idx])

    def next_image(self):
        """Steps one image forward, stopping at the last one."""
        self.goto(self.current_idx + 1)

    def prev_image(self):
        """Steps one image back, stopping at the first one."""
        self.goto(self.current_idx - 1)

    # ── Calibration ──────────────────────────────────────────
    def start_calib(self, mode: str):
        """Starts the calibration mode (``"line"`` or ``"circle"``)."""
        self.calib_mode = mode
        self._calib_pts = []
        self.calib_pts_changed.emit([])

    def cancel_calib(self):
        """Leaves calibration mode and discards the points clicked so far.

        Nothing is applied: the scale the Viewer already had stays in force,
        and the canvas is repainted without the drawing.
        """
        self.calib_mode = CALIB_MODE_NONE
        self._calib_pts = []
        self.calib_pts_changed.emit([])

    def add_calib_point(self, pt: QPointF):
        """Adds a calibration point. Emits calib_ready when there are enough."""
        self._calib_pts.append(pt)
        self.calib_pts_changed.emit(list(self._calib_pts))
        needed = 2 if self.calib_mode == CALIB_MODE_LINE else 3
        if len(self._calib_pts) >= needed:
            self.calib_ready.emit()

    @property
    def calib_pts(self) -> list[QPointF]:
        """The calibration points clicked so far, in image pixels.

        A copy, because the canvas paints from the drawing and the window
        counts it, and neither may mutate the list held here.
        """
        return list(self._calib_pts)

    def finish_calib_line(self, real_um: float) -> str | None:
        """Applies a line calibration; returns ``None`` or the named failure.

        The geometry is the calibration core's: this method only hands it the
        clicked points. A refused drawing emits nothing and keeps whatever
        scale the Viewer already had.
        """
        return self._finish(2, lambda p1, p2: line_calibration(p1, p2, real_um), CALIB_MODE_LINE)

    def finish_calib_circle(self, real_diam_um: float) -> str | None:
        """Applies a circle calibration; returns ``None`` or the named failure.

        Same contract as :meth:`finish_calib_line`: the circumscribed circle
        and the µm/px come from the core, and a refusal leaves the scale alone.
        """
        return self._finish(
            3,
            lambda p1, p2, p3: circle_calibration(p1, p2, p3, real_diam_um),
            CALIB_MODE_CIRCLE,
        )

    def _finish(
        self,
        needed: int,
        compute: Callable[..., LineCalibration | CircleCalibration],
        mode: str,
    ) -> str | None:
        """Applies the scale ``compute`` derives from the first ``needed`` points.

        Both modes end the same way: too few points is a named refusal, the
        core decides whether the drawing supports a scale, and only a scale
        that exists replaces the current one. ``None`` is the success signal,
        so nothing here reports success with a sentinel string.
        """
        if len(self._calib_pts) < needed:
            return FAILURE_NOT_ENOUGH_POINTS
        points = [(pt.x(), pt.y()) for pt in self._calib_pts[:needed]]
        result = compute(*points)
        if result.failure is not None:
            return result.failure
        assert result.um_per_px is not None  # no failure means there is a scale
        self._apply_calib(result.um_per_px, mode)
        return None

    def _apply_calib(self, um_per_px: float, mode_name: str):
        self.um_per_px = um_per_px
        self.calib_mode = CALIB_MODE_NONE
        self._calib_pts = []
        self.calib_pts_changed.emit([])
        self.calib_changed.emit(um_per_px, mode_name)
