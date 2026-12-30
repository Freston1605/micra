"""Behaviour of the two-stage composer and the segmentation backends."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from polyx.core.detect.protocol import Instance
from polyx.core.detect.sam import Sam2Segmenter
from polyx.core.detect.two_stage import TwoStageDetector
from polyx.core.detect.yolo import YoloSegModel

_SIZE = 220


class _BoxDetector:
    """Detector stub returning fixed boxes with distinct confidences."""

    names = {0: "PET", 1: "PP"}
    last_imgsz = 1024

    def __init__(self, boxes: list[tuple[float, float, float, float]]):
        self.boxes = boxes

    def load(self):
        return self

    def predict(self, image_path, **kwargs) -> list[Instance]:
        return [
            Instance(
                class_id=index % 2,
                class_name=("PET", "PP")[index % 2],
                conf=0.9 - 0.1 * index,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
            )
            for index, (x1, y1, x2, y2) in enumerate(self.boxes)
        ]


class _DroppingSegmenter:
    """Segmenter stub that emits one mask per kept box and omits empty ones."""

    names = {0: "particle"}
    last_imgsz = 0

    def __init__(self, dropped: set[int], reverse: bool = False):
        self.dropped = dropped
        self.reverse = reverse

    def load(self):
        return self

    def segment_from_boxes(self, image_path, boxes, **kwargs) -> list[Instance]:
        instances: list[Instance] = []
        for index, (x1, y1, x2, y2) in enumerate(boxes):
            if index in self.dropped:
                continue
            mask = np.zeros((_SIZE, _SIZE), dtype=bool)
            mask[int(y1) : int(y2), int(x1) : int(x2)] = True
            instances.append(
                Instance(
                    class_id=0,
                    class_name="particle",
                    conf=0.8,
                    x1=x1 + 1,
                    y1=y1 + 1,
                    x2=x2 - 1,
                    y2=y2 - 1,
                    mask=mask,
                    mask_source="sam2",
                )
            )
        if self.reverse:
            instances.reverse()
        return instances


def test_two_stage_pairs_masks_by_box_when_segmenter_drops_one(tmp_path: Path) -> None:
    boxes = [(20.0, 20.0, 60.0, 60.0), (80.0, 80.0, 120.0, 120.0), (140.0, 140.0, 180.0, 180.0)]
    composer = TwoStageDetector(_BoxDetector(boxes), _DroppingSegmenter({1}))

    detections = composer.predict(tmp_path / "plate.png")

    assert len(detections) == 3
    assert [detection.mask_source for detection in detections] == [
        "sam2",
        "detector-box",
        "sam2",
    ]
    assert (detections[0].x1, detections[0].y1, detections[0].x2, detections[0].y2) == (
        21.0,
        21.0,
        59.0,
        59.0,
    )
    assert detections[0].mask is not None and detections[0].mask[40, 40]
    assert not detections[0].mask[100, 100]
    assert detections[1].mask is None
    assert (detections[1].x1, detections[1].y1, detections[1].x2, detections[1].y2) == (
        80.0,
        80.0,
        120.0,
        120.0,
    )
    assert detections[2].mask is not None and detections[2].mask[160, 160]
    assert not detections[2].mask[40, 40]


def test_two_stage_matches_segments_by_box_regardless_of_order(tmp_path: Path) -> None:
    boxes = [(20.0, 20.0, 60.0, 60.0), (80.0, 80.0, 120.0, 120.0), (140.0, 140.0, 180.0, 180.0)]
    composer = TwoStageDetector(
        _BoxDetector(boxes),
        _DroppingSegmenter({1}, reverse=True),
        fallback_on_failure=False,
    )

    detections = composer.predict(tmp_path / "plate.png")

    assert len(detections) == 2
    assert [detection.class_name for detection in detections] == ["PET", "PET"]
    assert [detection.mask_source for detection in detections] == ["sam2", "sam2"]
    assert detections[0].mask is not None and detections[0].mask[40, 40]
    assert detections[1].mask is not None and detections[1].mask[160, 160]


def test_sam2_segmenter_reports_the_particle_class_map(tmp_path: Path) -> None:
    segmenter = Sam2Segmenter(tmp_path / "sam2.pt")

    assert segmenter.names == {0: "particle"}


class _FakeTensor:
    """Minimal tensor wrapper exposing the numpy conversion Ultralytics uses."""

    def __init__(self, values: np.ndarray):
        self._values = values

    def cpu(self):
        return self

    def numpy(self) -> np.ndarray:
        return self._values


class _FakeBoxes:
    """One detection box with class 1 and confidence 0.9."""

    def __init__(self):
        self.xyxy = _FakeTensor(np.array([[10.0, 20.0, 30.0, 40.0]], dtype=np.float32))
        self.conf = _FakeTensor(np.array([0.9], dtype=np.float32))
        self.cls = _FakeTensor(np.array([1.0], dtype=np.float32))

    def __len__(self) -> int:
        return 1


class _FakeResult:
    """Single-box Ultralytics result with or without masks."""

    def __init__(self, masks: object = None):
        self.boxes = _FakeBoxes()
        self.masks = masks


def test_yolo_seg_keeps_mask_source_when_ultralytics_returns_no_masks(
    monkeypatch, tmp_path: Path
) -> None:
    model = YoloSegModel(tmp_path / "seg.pt")
    model.names = {0: "PET", 1: "PP"}
    monkeypatch.setattr(model, "_predict_with_fallback", lambda *args, **kwargs: [_FakeResult()])

    detections = model.predict(tmp_path / "plate.png")

    assert len(detections) == 1
    detection = detections[0]
    assert detection.mask is None
    assert detection.mask_source == "yolo-seg"
    assert detection.class_name == "PP"
    assert (detection.x1, detection.y1, detection.x2, detection.y2) == (10.0, 20.0, 30.0, 40.0)
