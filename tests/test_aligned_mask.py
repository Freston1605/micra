"""The green contour must sit ON the particle, not beside it.

This failure was fixed once in ``draw_measurement`` and came back through the
side door: ``_record_particle`` did the same job and had its own margin copied
by hand -- ``0.35 * min(side)`` against the real ``0.50 * max(side)`` of
``box_margin()``. Two origins for the same mask, so the contour came out
shifted over the photo. It was seen by eye in the report.

The crop margin, origin, segmentation and contour now live in one shared helper,
``draw_mask_overlay``. These tests are behavioural: they call the helper and
both consumers, and check that the green contour overlaps the bright particle
and that both consumers produce the same crop geometry. If a third copy
appears with its own margin, they fail here.
"""

from __future__ import annotations

import base64
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

import polyx.core.measure as M
from polyx.core.detect.protocol import Instance as Detection
from polyx.gui.report.particle import _record_particle


def _write_png(path: Path, image: np.ndarray) -> None:
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    path.write_bytes(buffer.tobytes())


def _particle_photo(tmp_path, cx=300, cy=200, r=34):
    """A single bright particle, away from the crop centre.

    Deliberately off-centre: with the particle in the centre, a shifted contour
    is hidden and the test would pass even while broken.
    """
    img = np.full((420, 620, 3), 18, np.uint8)
    cv2.circle(img, (cx, cy), r, (60, 210, 240), -1)
    path = tmp_path / "plate.png"
    _write_png(path, img)
    det = Detection(
        class_id=0, class_name="PET", conf=0.9, x1=cx - r, y1=cy - r, x2=cx + r, y2=cy + r
    )
    det.number = 1
    M.apply_to_detection(det, img, 30.0)
    return img, path, det


def _box_photo(tmp_path, box_width, box_height):
    """A bright ellipse inside a box of the requested width and height.

    The box is centred with room for its full margin on every side, so the crop
    is not clipped by the image edge and its geometry can be compared exactly.
    """
    margin = M.box_margin(box_width, box_height)
    image_width = box_width + 2 * margin + 80
    image_height = box_height + 2 * margin + 80
    img = np.full((image_height, image_width, 3), 18, np.uint8)
    cx, cy = image_width // 2, image_height // 2
    rx, ry = max(2, int(box_width * 0.38)), max(2, int(box_height * 0.38))
    cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, (60, 210, 240), -1)
    x1, y1 = cx - box_width // 2, cy - box_height // 2
    det = Detection(
        class_id=0,
        class_name="PET",
        conf=0.9,
        x1=float(x1),
        y1=float(y1),
        x2=float(x1 + box_width),
        y2=float(y1 + box_height),
    )
    det.number = 1
    path = tmp_path / f"plate_{box_width}x{box_height}.png"
    _write_png(path, img)
    M.apply_to_detection(det, img, 30.0)
    return img, path, det


def _centroids(vis):
    """Centroid of the drawn green contour and of the bright particle, in px."""
    b, g, r = vis[:, :, 0].astype(int), vis[:, :, 1].astype(int), vis[:, :, 2].astype(int)
    # The contour is pure green; the particle is yellow (R and G high).
    green = (g > 150) & (b < 90) & (r < 90)
    bright = (g > 120) & (r > 120)
    if not green.any() or not bright.any():
        return None, None
    ys, xs = np.nonzero(green)
    yb, xb = np.nonzero(bright)
    return (xs.mean(), ys.mean()), (xb.mean(), yb.mean())


def test_draw_measurement_puts_the_contour_on_the_particle(tmp_path):
    img, _, det = _particle_photo(tmp_path)
    par, morphology = M.draw_measurement(img, det, zoom=1)
    assert par is not None and morphology.ok
    vis = par[:, par.shape[1] // 2 :]
    green_center, particle_center = _centroids(vis)
    assert green_center is not None, "the contour was not drawn"
    deviation = float(
        np.hypot(green_center[0] - particle_center[0], green_center[1] - particle_center[1])
    )
    assert deviation < 4, f"the contour is {deviation:.1f} px away from the particle"


def test_report_card_puts_the_contour_on_the_particle(tmp_path):
    """The copy that had drifted out of sync.

    With the old margin (0.35 of the shorter side instead of the 0.50 of the
    longer side) the contour was displaced about 10 px over a 68 px particle.
    """
    _, path, det = _particle_photo(tmp_path)
    html = _record_particle(det, path, 30.0, "1 test")
    assert html, "the card was not generated"
    match = re.search(r"data:image/png;base64,([A-Za-z0-9+/=]+)", html)
    assert match, "the card carries no image"
    data = np.frombuffer(base64.b64decode(match.group(1)), dtype=np.uint8)
    par = cv2.imdecode(data, cv2.IMREAD_COLOR)
    assert par is not None

    vis = par[:, par.shape[1] // 2 :]
    green_center, particle_center = _centroids(vis)
    assert green_center is not None, "the contour was not drawn"
    # The card is rescaled for the report, so the deviation is measured as a
    # fraction of the width instead of in absolute pixels.
    deviation = float(
        np.hypot(green_center[0] - particle_center[0], green_center[1] - particle_center[1])
    )
    assert deviation < 0.06 * vis.shape[1], (
        f"the contour is {deviation:.0f} px away from the particle "
        f"(width {vis.shape[1]} px): the crop and the mask do not share an origin"
    )


@pytest.mark.parametrize("box_width,box_height", [(90, 30), (30, 90), (60, 60)])
def test_shared_overlay_uses_box_margin_on_the_long_side(tmp_path, box_width, box_height):
    """The shared helper crops with the same ``box_margin`` as ``segment``.

    Any function that draws a ``segment`` mask over its photo must crop with
    ``box_margin()``, measured on the longer side. Boxes with different
    proportions are where min and max diverge.
    """
    img, _, det = _box_photo(tmp_path, box_width, box_height)
    par = M.draw_mask_overlay(img, det, zoom=1)
    assert par is not None

    margin = int(max(3, round(0.50 * max(box_width, box_height))))
    assert M.box_margin(box_width, box_height) == margin
    x1 = max(0, int(det.x1) - margin)
    y1 = max(0, int(det.y1) - margin)
    x2 = min(img.shape[1], int(np.ceil(det.x2)) + margin)
    y2 = min(img.shape[0], int(np.ceil(det.y2)) + margin)
    assert par.shape == (y2 - y1, 2 * (x2 - x1), 3)

    vis = par[:, par.shape[1] // 2 :]
    green_center, particle_center = _centroids(vis)
    assert green_center is not None, "the contour was not drawn"
    deviation = float(
        np.hypot(green_center[0] - particle_center[0], green_center[1] - particle_center[1])
    )
    assert deviation < 4, f"the contour is {deviation:.1f} px away from the particle"


@pytest.mark.parametrize("box_width,box_height", [(360, 120), (120, 360)])
def test_both_consumers_produce_identical_crop_geometry(tmp_path, box_width, box_height):
    """The measurement view and the report card crop the same box identically.

    For a box with different width and height, a margin computed from the
    shorter side is visibly different from the longer-side rule. These boxes
    are wide enough that the report card does not upscale, so both outputs are
    the raw side-by-side crop and their left halves must be pixel-identical.
    """
    img, path, det = _box_photo(tmp_path, box_width, box_height)
    measured, morphology = M.draw_measurement(img, det, zoom=1)
    assert measured is not None and morphology.ok

    html = _record_particle(det, path, 30.0, "1 test")
    assert html, "the card was not generated"
    match = re.search(r"data:image/png;base64,([A-Za-z0-9+/=]+)", html)
    assert match, "the card carries no image"
    data = np.frombuffer(base64.b64decode(match.group(1)), dtype=np.uint8)
    card = cv2.imdecode(data, cv2.IMREAD_COLOR)
    assert card is not None

    assert card.shape == measured.shape
    half = measured.shape[1] // 2
    assert np.array_equal(card[:, :half], measured[:, :half])
