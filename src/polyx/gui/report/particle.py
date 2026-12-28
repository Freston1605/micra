"""Particle card with mask overlay for the report's card section.

``_record_particle`` asks the measurement drawing module for the shared
particle-crop overlay, encodes it as PNG and appends the pixel→µm accounting
with Feret/geodesic for comparison. The crop, margin and contour live in
``polyx.core.measure.drawing`` so the report card and the Viewer measurement
view cannot drift apart. It keeps heavy imports lazy (cv2,
``polyx.core.measure.*``) and returns ``""`` on any failure so the report never
crashes over a bad crop.
"""

from __future__ import annotations

from polyx.core.i18n import _

from .markup import method_label

# Marker that is replaced by the final section number during assembly.
NUM = "@@N@@"


def _record_particle(det, image_path_2, um_por_px: float | None, title: str) -> str:
    """Crop of a particle with its mask and the px-to-µm count.

    The complete conversion is shown — pixels measured, the scale of
    THAT photo and the result — because a size in µm without the count
    that produced it cannot be checked, and this is the particle that
    carries the most weight in any conclusion about maximum size.
    """
    if det is None or not image_path_2:
        return ""
    try:
        # cv2 is imported here and not at the top: this module does so in the rest of
        # the functions to avoid loading OpenCV when only text is requested.
        import cv2

        from polyx.core.measure.calibration import read_image
        from polyx.core.measure.drawing import draw_mask_overlay

        bgr = read_image(image_path_2)
        if bgr is None:
            return ""
        # Crop margin, origin, segmentation and contour are owned by
        # draw_mask_overlay; the report only chooses its green stroke and the
        # card's fit-to-width scale rule.
        par = draw_mask_overlay(
            bgr,
            det,
            contour_color=(0, 255, 0),
            contour_thickness=None,
            fit_width=620,
            max_zoom=4.0,
        )
        if par is None:
            return ""
        ok, buf = cv2.imencode(".png", par)
        if not ok:
            return ""
        from .markup import _img_b64

        img = f"<img src='data:image/png;base64,{_img_b64(buf.tobytes())}' style='max-width:100%'>"
    except Exception:  # noqa: BLE001
        # A particle that cannot be cropped cannot bring down the report
        # entirely: the card is illustrative and the tables are already computed.
        return ""

    length_px_2 = (det.length_um / um_por_px) if (det.length_um and um_por_px) else None
    account = ""
    if length_px_2 and um_por_px:
        account = (
            f"<p style='font-family:monospace;font-size:10pt'>"
            f"{length_px_2:.1f} px &times; {um_por_px:.4f} µm/px = "
            f"<strong>{det.length_um:.0f} µm</strong></p>"
        )
        # The three measurements together: if the equivalent rectangle jumps
        # relative to the other two, the particle edge is jagged and the
        # size deserves a look.
        others = []
        if det.feret_um:
            others.append(
                f"<tr><td>{_('Maximum Feret (chord)')}</td><td>{det.feret_um:.0f}</td></tr>"
            )
        if det.geodesic_um:
            others.append(
                f"<tr><td>{_('Geodesic (follows the curve)')}</td><td>{det.geodesic_um:.0f}</td></tr>"
            )
        if others:
            account += (
                f"<table class='data'><tr>{_('<th>Measure</th><th>µm</th>')}</tr>"
                f"{''.join(others)}</table>"
                f"<p>{_('The larger of the first two is reported')}"
                + (
                    _(", here by <strong>%(method)s</strong>")
                    % {"method": method_label(det.method_length)}
                    if det.method_length
                    else ""
                )
                + ".</p>"
            )
    return (
        f"<h3>{NUM}.{title}</h3>"
        + _(
            "<p>On the left the particle; on the right, in green, the outline that was measured on it.</p>"
        )
        + f"{img}{account}"
    )
