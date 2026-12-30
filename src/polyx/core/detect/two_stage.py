"""Two-stage detection: a detector proposes boxes, a segmenter refines them into masks.

The composer keeps the detector's classification/confidence and attaches the
segmenter's mask to each Instance, falling back to the detector's box-only
instance when segmentation fails for a given particle.
"""

from __future__ import annotations

from .protocol import (
    DetectionSource,
    Instance,
    SegmentationPrompts,
    SegmentationSource,
    SinglePassDetectionSource,
)


def _overlap_fraction(box: tuple[float, float, float, float], seg: Instance) -> float:
    """Return how much of the smaller of the two boxes their overlap covers."""
    x1 = max(box[0], seg.x1)
    y1 = max(box[1], seg.y1)
    x2 = min(box[2], seg.x2)
    y2 = min(box[3], seg.y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    intersection = (x2 - x1) * (y2 - y1)
    box_area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    seg_area = max(0.0, seg.x2 - seg.x1) * max(0.0, seg.y2 - seg.y1)
    smaller = min(box_area, seg_area)
    return intersection / smaller if smaller > 0.0 else 0.0


def _pair_segments(
    boxes: list[tuple[float, float, float, float]], seg_instances: list[Instance]
) -> dict[int, Instance]:
    """Match each segmenter instance to the detection box it overlaps most."""
    ranked: list[tuple[float, int, int]] = []
    for det_index, box in enumerate(boxes):
        for seg_index, seg in enumerate(seg_instances):
            score = _overlap_fraction(box, seg)
            if score > 0.0:
                ranked.append((score, det_index, seg_index))
    ranked.sort(key=lambda item: item[0], reverse=True)
    paired: dict[int, Instance] = {}
    used_segments: set[int] = set()
    for _score, det_index, seg_index in ranked:
        if det_index in paired or seg_index in used_segments:
            continue
        paired[det_index] = seg_instances[seg_index]
        used_segments.add(seg_index)
    return paired


class TwoStageDetector(SinglePassDetectionSource, DetectionSource):
    """Compose a detector (stage 1) with a segmenter (stage 2)."""

    def __init__(
        self,
        detector: DetectionSource,
        segmenter: SegmentationSource,
        segmenter_conf: float = 0.0,
        fallback_on_failure: bool = True,
    ):
        self.detector = detector
        self.segmenter = segmenter
        self.segmenter_conf = segmenter_conf
        self.fallback_on_failure = fallback_on_failure
        self._names: dict = {}
        self._last_imgsz: int = 0

    def load(self) -> TwoStageDetector:
        """Returns the composer after loading both stages.

        The class map is copied from the detector, because the segmenter does
        not classify; a detector that cannot report names leaves the map
        empty rather than failing the load.
        """
        self.detector.load()
        self.segmenter.load()
        try:
            self._names = dict(self.detector.names)
        except Exception:  # noqa: BLE001
            self._names = {}
        return self

    def predict(
        self, image_path, conf=0.25, iou=0.45, imgsz=640, device="0", **kwargs
    ) -> list[Instance]:
        """Returns detector instances with the segmenter's masks attached.

        Stage one proposes the boxes on the full image; stage two segments
        each box and every returned instance is paired with the detection
        whose box it overlaps most, so a segmenter that omits empty masks
        does not shift the remaining masks onto the wrong detections. The
        detector keeps its class and confidence, while the box is narrowed
        to the mask bounds when the segmenter reports a non-empty box. An
        instance whose segmentation produced no mask is dropped, unless
        ``fallback_on_failure`` is set, in which case it survives with its
        box geometry and ``mask_source`` marked ``detector-box``. A detector
        that finds nothing returns immediately and the segmenter is never
        called.
        """
        boxes_instances = self.detector.predict(
            image_path, conf=conf, iou=iou, imgsz=imgsz, device=device, **kwargs
        )
        if not boxes_instances:
            return boxes_instances

        boxes = [(d.x1, d.y1, d.x2, d.y2) for d in boxes_instances]
        seg_instances: list[Instance] = []
        try:
            if hasattr(self.segmenter, "segment_from_boxes"):
                seg_instances = self.segmenter.segment_from_boxes(
                    image_path, boxes, conf=self.segmenter_conf or conf
                )
            else:
                prompts = SegmentationPrompts(boxes=boxes)
                seg_instances = self.segmenter.segment(image_path, prompts)
        except Exception:  # noqa: BLE001
            seg_instances = []

        # Merge: keep detector class/conf, attach segmenter mask.
        usable_segments = [
            seg
            for seg in seg_instances
            if seg is not None and getattr(seg, "mask", None) is not None
        ]
        seg_by_detection = _pair_segments(boxes, usable_segments)
        out: list[Instance] = []
        for i, det in enumerate(boxes_instances):
            seg = seg_by_detection.get(i)
            if seg is not None and getattr(seg, "mask", None) is not None:
                det.mask = seg.mask
                det.mask_rle = getattr(seg, "mask_rle", None)
                det.mask_source = getattr(seg, "mask_source", None) or "segmenter"
                det.mask_offset = getattr(seg, "mask_offset", None)
                # refine box from mask if segmenter provided one
                if seg.x2 > seg.x1 and seg.y2 > seg.y1:
                    det.x1, det.y1, det.x2, det.y2 = seg.x1, seg.y1, seg.x2, seg.y2
                out.append(det)
            else:
                if self.fallback_on_failure:
                    det.mask_source = det.mask_source or "detector-box"
                    out.append(det)
        self._last_imgsz = getattr(self.detector, "last_imgsz", 0)
        return out

    def predict_sliced(
        self, image_path, conf=0.10, iou=0.45, tile=1024, overlap=0.25, device="0", **kwargs
    ):
        """Returns the detector's sliced predictions, without segmentation.

        Only stage one runs here: tiles are stitched by the detector and the
        output carries no masks, so the measurement layer falls back to the
        box. Callers that need masks on a tiled image must segment the
        stitched boxes themselves.
        """
        # Fall back to detector-only sliced prediction; segmentation on tiles
        # is left to callers that need it.
        return self.detector.predict_sliced(
            image_path, conf=conf, iou=iou, tile=tile, overlap=overlap, device=device, **kwargs
        )

    @property
    def names(self):
        """Returns the class map, falling back to the detector's live map.

        ``load`` caches a copy, but the composer can be used without calling
        ``load`` first, so an empty cache reads through to the detector.
        """
        return self._names or getattr(self.detector, "names", {})

    @property
    def last_imgsz(self):
        """Returns the detector's inference size from the last ``predict``.

        The value is copied at the end of the merge, so it describes stage
        one; the segmenter's own resizing is not reported.
        """
        return self._last_imgsz


def build_two_stage(
    detector: DetectionSource, segmenter: SegmentationSource, **kwargs
) -> TwoStageDetector:
    """Returns a :class:`TwoStageDetector` pairing the two given stages.

    The keyword arguments are forwarded unchanged to the constructor, so
    ``segmenter_conf`` and ``fallback_on_failure`` are set here rather than
    on the returned object.
    """
    return TwoStageDetector(detector, segmenter, **kwargs)
