"""Draws the measurement overlay: mask contour, Feret line or geodesic path."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import cv2
import numpy as np

from .geodesic import path_geodesic
from .morphology_constants import Method
from .segmentation import box_margin, segment
from .shape import extremes_feret, measure


def _draw_feret(vis: np.ndarray, mask: np.ndarray, p, q, color) -> float:
    """Draws the Feret line: solid inside the particle, dashed outside.

    Returns what fraction of the segment falls OUTSIDE the mask, so it can be
    stated with a number instead of left to the eye.

    It is drawn this way because Feret is the separation of two calipers, not
    a path: on a concave particle the segment goes outside, and that is
    correct. As a continuous line it looked like a measurement error.
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    length = float(np.hypot(*(q - p)))
    if length < 1:
        return 0.0
    n = int(length) + 1
    ts = np.linspace(0.0, 1.0, n)
    pts = p[None, :] + ts[:, None] * (q - p)[None, :]
    xs = np.clip(pts[:, 0].round().astype(int), 0, mask.shape[1] - 1)
    ys = np.clip(pts[:, 1].round().astype(int), 0, mask.shape[0] - 1)
    inside = mask[ys, xs] > 0
    for k in range(n - 1):
        # Outside the particle, one pixel out of three: the dashed stroke is
        # what distinguishes "here the jaw does not touch" from "here it was measured".
        if not inside[k] and (k % 3):
            continue
        cv2.line(vis, (xs[k], ys[k]), (xs[k + 1], ys[k + 1]), color, 1)
    return float((~inside).mean())


def draw_mask_overlay(
    bgr: np.ndarray,
    det,
    *,
    contour_color: tuple[int, int, int] = (0, 220, 0),
    contour_thickness: int | None = 1,
    zoom: float = 1,
    fit_width: int | None = None,
    max_zoom: float = 4.0,
    annotate: Callable[..., None] | None = None,
) -> np.ndarray | None:
    """Side-by-side particle crop with the measured mask contour on the right.

    The left half is the photo crop; the right half is the same crop with the
    contour of ``segment`` drawn on it, so the outline can be judged against
    the particle instead of trusted. It returns ``None`` when the particle
    cannot be segmented or the crop is empty.

    The crop margin, its origin and the segmentation are owned here, using the
    same ``box_margin`` as ``segment``. Every consumer (the Viewer measurement
    view and the report card) goes through this function, so a change to the
    margin or crop origin cannot realign one without the other: the mask was
    computed on one crop, and the background shown beneath it must be read
    from the same origin.

    ``zoom`` upscales both halves by that factor with nearest-neighbour
    interpolation. When ``fit_width`` is given, the scale instead goes toward
    that pixel width, capped at ``max_zoom`` and never shrinking the crop.
    ``contour_thickness=None`` picks the report's proportional stroke,
    ``max(1, min(crop height, crop width) // 90)``. ``annotate``, when given,
    is called with ``(overlay, mask, contours)`` after the contour is drawn
    and before the halves are joined and scaled, so callers can draw
    measurement marks on top.
    """
    x1, y1, x2, y2 = det.x1, det.y1, det.x2, det.y2
    mask = segment(bgr, x1, y1, x2, y2)
    if mask is None:
        return None
    margin = box_margin(x2 - x1, y2 - y1)
    ox, oy = max(0, int(x1) - margin), max(0, int(y1) - margin)
    sub = bgr[oy : oy + mask.shape[0], ox : ox + mask.shape[1]].copy()
    if sub.size == 0:
        return None

    overlay = sub.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    thickness = contour_thickness
    if thickness is None:
        thickness = max(1, min(sub.shape[:2]) // 90)
    cv2.drawContours(overlay, contours, -1, contour_color, thickness)
    if annotate is not None:
        annotate(overlay, mask, contours)

    par = np.hstack([sub, overlay])
    scale = zoom
    if fit_width is not None:
        scale = min(max_zoom, fit_width / max(1, par.shape[1]))
    if scale > 1:
        par = cv2.resize(par, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    return par


def draw_measurement(bgr: np.ndarray, det, zoom: int = 4):
    """Crop of the particle with the measurement applied to it, drawn on top.

    Returns (image, Morphology) or (None, None). The image carries the mask
    contour and, on top, the Feret line or the geodesic path depending on
    which of the two decided the size, so it is visible EXACTLY what that
    particle was measured on and nobody has to take it on faith. The crop and
    mask contour come from ``draw_mask_overlay``; this function only adds the
    measurement-specific marks.
    """
    try:
        measured = []

        def annotate(overlay: np.ndarray, mask: np.ndarray, contours: Sequence[np.ndarray]) -> None:
            morphology = measure(mask)
            if morphology.ok:
                if morphology.method == Method.GEODESIC:
                    path = path_geodesic(mask)
                    for k in range(1, len(path)):
                        cv2.line(overlay, path[k - 1], path[k], (255, 80, 255), 1)
                elif contours:
                    ext = extremes_feret(max(contours, key=cv2.contourArea))
                    if ext:
                        outside = _draw_feret(overlay, mask, ext[0], ext[1], (0, 210, 255))
                        for q in ext:
                            cv2.circle(overlay, q, 2, (0, 210, 255), -1)
                        morphology.feret_outside = outside
            measured.append(morphology)

        par = draw_mask_overlay(bgr, det, zoom=zoom, annotate=annotate)
        if par is None or not measured:
            return None, None
        return par, measured[0]
    except Exception as exc:  # noqa: BLE001
        try:
            from polyx.core.provenance.observability import logger_for

            logger_for("detector").warning("draw_measurement failed: %s", exc)
        except Exception:  # noqa: BLE001, S110
            pass
        return None, None


__all__ = ["_draw_feret", "draw_mask_overlay", "draw_measurement"]
