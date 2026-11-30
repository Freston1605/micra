"""Native threshold/connected-component detector (no ML dependencies)."""

from __future__ import annotations

from pathlib import Path

import cv2

from .protocol import (
    DetectionSource,
    Instance,
    SinglePassDetectionSource,
)


class NativeDetector(SinglePassDetectionSource, DetectionSource):
    """Threshold + connected-component detector.

    This is a fallback detector that uses classical computer vision
    (thresholding + connected components) instead of a learned model.
    It requires no GPU and no ML dependencies.
    """

    def __init__(self, threshold: int = 127, min_area: int = 10, max_area: int = 100000):
        self.threshold = threshold
        self.min_area = min_area
        self.max_area = max_area
        self._names: dict[int, str] = {0: "particle"}
        self._last_imgsz: int = 0

    def load(self) -> NativeDetector:
        """Returns the detector itself, since there are no weights to load.

        The method exists so the backend satisfies the ``DetectionSource``
        protocol, whose engine calls ``load`` lazily before the first
        prediction. Thresholding has no model state to initialize.
        """
        return self

    def predict(
        self,
        image_path: str | Path,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        device: str = "0",
        **kwargs,
    ) -> list[Instance]:
        """Run threshold + connected components on a single image."""
        img = cv2.imread(str(image_path))
        if img is None:
            return []
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, self.threshold, 255, cv2.THRESH_BINARY)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(  # noqa: RUF059
            binary, connectivity=8
        )

        instances = []
        for i in range(1, num_labels):  # Skip background (label 0)
            area = stats[i, cv2.CC_STAT_AREA]
            if area < self.min_area or area > self.max_area:
                continue
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            cx, cy = centroids[i]  # noqa: RUF059

            instances.append(
                Instance(
                    class_id=0,
                    class_name="particle",
                    conf=conf,
                    x1=float(x),
                    y1=float(y),
                    x2=float(x + w),
                    y2=float(y + h),
                )
            )

        return instances

    def predict_sliced(
        self,
        image_path: str | Path,
        conf: float = 0.10,
        iou: float = 0.45,
        tile: int = 1024,
        overlap: float = 0.25,
        device: str = "0",
        **kwargs,
    ) -> list[Instance]:
        """Returns the detections of a single full-image pass.

        The tiling parameters are ignored: connected components are computed
        once over the whole image, which is what makes the classical backend
        independent of a tile size. The result is identical to ``predict``
        with the same ``conf`` and ``iou``.
        """
        # For now, just call the regular predict
        return self.predict(image_path, conf=conf, iou=iou, **kwargs)

    @property
    def names(self) -> dict[int, str]:
        """Returns the single-entry class map, ``{0: "particle"}``.

        The threshold detector has no notion of classes, so every component
        it emits belongs to class 0.
        """
        return self._names

    @property
    def last_imgsz(self) -> int:
        """Returns the inference image size, which stays at 0 here.

        The attribute is never written because this backend does not resize
        or letterbox the image; it is exposed only to complete the protocol.
        """
        return self._last_imgsz
