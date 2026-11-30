"""TP/FP/FN computation, confusion matrix and per-class P/R/F1 (COCO standard)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from polyx.core.detect.protocol import Instance as Detection
from polyx.core.i18n import lazy

# ────────────────────────────────────────────────────────────────────
# Labels for display, resolved when they are shown.
#
# IMPORTANT: the internal logic still uses the short attributes
# tp / fp / fn / miscls (and the precision/recall/f1 properties). These
# constants ONLY change how they are shown to the end user in the
# interface, the console and the reports; the computation is unaffected.
#
# They are lazy because a table header or a KPI card built at import time
# would otherwise freeze the language of the moment.
# ────────────────────────────────────────────────────────────────────
LABEL_TP = lazy("True positives")
LABEL_FP = lazy("False positives")
LABEL_FN = lazy("False negatives")
LABEL_MISCLS = lazy("Misclassified")

# Code -> readable label map (useful for tables/filters)
LABELS_BY_CODE = {
    "TP": LABEL_TP,
    "FP": LABEL_FP,
    "FN": LABEL_FN,
    "MISCLS": LABEL_MISCLS,
}


def iou(a: Detection, b: Detection) -> float:
    """Returns the intersection over union of two boxes, in ``[0, 1]``.

    Both boxes are axis-aligned in absolute pixel coordinates, so the
    intersection is the overlap rectangle clipped to a non-negative width and
    height and the union is the sum of the two box areas minus that
    intersection. Boxes that do not overlap return 0.0, and so does a
    degenerate union, which keeps the value usable as a threshold test. Masks
    are ignored; :func:`mask_iou` is the version that uses them.
    """
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = (a.w * a.h) + (b.w * b.h) - inter
    return inter / union if union > 0 else 0.0


def mask_iou(a: Detection, b: Detection) -> float:
    """IoU on masks when both have them; falls back to box IoU otherwise."""
    ma = getattr(a, "mask", None)
    mb = getattr(b, "mask", None)
    if ma is None or mb is None:
        return iou(a, b)
    ma = np.asarray(ma).astype(bool)
    mb = np.asarray(mb).astype(bool)
    if ma.shape != mb.shape:
        return iou(a, b)
    inter = np.logical_and(ma, mb).sum()
    union = np.logical_or(ma, mb).sum()
    if union <= 0:
        return 0.0
    return float(inter) / float(union)


@dataclass
class MatchResult:
    """Result of pred vs GT matching for one image.

    The four counters are the serialised projection of the decision:
    ``miscls`` counts a prediction that overlaps a ground-truth box above the
    threshold but carries a different class, so it is neither a true positive
    nor a plain false positive. The index lists say which prediction and
    which ground truth produced each count, and ``has_identity`` records
    whether they survived: a folder reopened from disk can keep the counters
    without the pairing, and a reader must then describe the numbers without
    indexing boxes.
    """

    tp: int = 0
    fp: int = 0
    fn: int = 0
    miscls: int = 0  # located correctly but wrong class
    # (pred_idx, gt_idx) lists for each category
    tp_pairs: list[tuple[int, int]] = field(default_factory=list)
    fp_idx: list[int] = field(default_factory=list)  # indices into preds
    fn_idx: list[int] = field(default_factory=list)  # indices into gts
    miscls_pairs: list[tuple[int, int]] = field(default_factory=list)
    #: ``False`` when only the four counters survived and the pair indices did
    #: not: a folder reopened from disk whose stored counters cannot be
    #: reproduced (a mask-matched run has no masks in ``detections.csv``) still
    #: knows *how many* errors it made, but not *which* boxes were paired. A
    #: reader that draws a matrix or a list must not treat those counts as an
    #: identity it can index, or it would apply a rule the run did not use.
    has_identity: bool = field(default=True, compare=False, repr=False)


def match_image(
    preds: list[Detection], gts: list[Detection], iou_thr: float = 0.5, use_mask_iou: bool = False
) -> MatchResult:
    """Matches predictions to GTs by IoU. Greedy, descending by confidence."""
    res = MatchResult()
    if not preds and not gts:
        return res
    if not preds:
        res.fn = len(gts)
        res.fn_idx = list(range(len(gts)))
        return res
    if not gts:
        res.fp = len(preds)
        res.fp_idx = list(range(len(preds)))
        return res

    pred_order = sorted(range(len(preds)), key=lambda i: -preds[i].conf)
    gt_used = [False] * len(gts)
    pred_matched = [False] * len(preds)

    for pi in pred_order:
        best_iou = 0.0
        best_gi = -1
        for gi, gt in enumerate(gts):
            if gt_used[gi]:
                continue
            if use_mask_iou:  # noqa: SIM108
                v = mask_iou(preds[pi], gt)
            else:
                v = iou(preds[pi], gt)
            if v > best_iou:
                best_iou = v
                best_gi = gi
        if best_gi >= 0 and best_iou >= iou_thr:
            gt_used[best_gi] = True
            pred_matched[pi] = True
            if preds[pi].class_id == gts[best_gi].class_id:
                res.tp += 1
                res.tp_pairs.append((pi, best_gi))
            else:
                res.miscls += 1
                res.miscls_pairs.append((pi, best_gi))
    for pi, m in enumerate(pred_matched):
        if not m:
            res.fp += 1
            res.fp_idx.append(pi)
    for gi, u in enumerate(gt_used):
        if not u:
            res.fn += 1
            res.fn_idx.append(gi)
    return res


@dataclass
class ClassMetrics:
    """Counters for one class, and the precision, recall and F1 built from them.

    ``tp`` and ``fp`` are counted against the predicted class and ``fn``
    against the ground-truth class, which is what makes the three ratios
    below class-local: a misclassified prediction contributes a false
    positive to the class it claimed and a false negative to the class it
    missed.
    """

    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        """Returns ``tp / (tp + fp)``, or 0.0 when nothing was predicted.

        The denominator is every prediction attributed to the class,
        including the ones that matched a box of another class.
        """
        d = self.tp + self.fp
        return self.tp / d if d else 0.0

    @property
    def recall(self) -> float:
        """Returns ``tp / (tp + fn)``, or 0.0 when the class has no particles.

        The denominator is every ground-truth particle of the class, so a
        missed or misclassified particle lowers it.
        """
        d = self.tp + self.fn
        return self.tp / d if d else 0.0

    @property
    def f1(self) -> float:
        """Returns the harmonic mean of precision and recall.

        It is ``2pr / (p + r)``, which weights the two equally and collapses
        to 0.0 when both are zero rather than dividing by zero.
        """
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0


def _add_to_classes(preds: list[Detection], gts: list[Detection], m: MatchResult, out) -> None:
    """Fold one already-decided match into the per-class counters."""
    # TP per class: use the TP pairs
    for pi, gi in m.tp_pairs:  # noqa: B007
        cid = preds[pi].class_id
        if cid in out:
            out[cid].tp += 1
    # FP per predicted class
    for pi in m.fp_idx:
        cid = preds[pi].class_id
        if cid in out:
            out[cid].fp += 1
    # FN per GT class
    for gi in m.fn_idx:
        cid = gts[gi].class_id
        if cid in out:
            out[cid].fn += 1
    # miscls: counts as FP of the prediction + FN of the GT
    for pi, gi in m.miscls_pairs:
        cid_p = preds[pi].class_id
        cid_g = gts[gi].class_id
        if cid_p in out:
            out[cid_p].fp += 1
        if cid_g in out:
            out[cid_g].fn += 1


def per_class_from_matches(
    matches: Iterable[tuple[list[Detection], list[Detection], MatchResult]],
    class_ids: list[int],
) -> dict[int, ClassMetrics]:
    """Per-class counters over matches that were already decided.

    The caller passes the pairs the run performed; nothing is matched again,
    so a report cannot disagree with the run it describes.
    """
    out = {cid: ClassMetrics() for cid in class_ids}
    for preds, gts, match in matches:
        _add_to_classes(preds, gts, match, out)
    return out


def aggregate_per_class(
    all_preds: list[list[Detection]],
    all_gts: list[list[Detection]],
    class_ids: list[int],
    iou_thr: float = 0.5,
    use_mask_iou: bool = False,
) -> dict[int, ClassMetrics]:
    """Returns {class_id: ClassMetrics} summed over all images."""
    return per_class_from_matches(
        (
            (preds, gts, match_image(preds, gts, iou_thr, use_mask_iou=use_mask_iou))
            for preds, gts in zip(all_preds, all_gts)  # noqa: B905
        ),
        class_ids,
    )


def _add_to_matrix(cm: np.ndarray, idx_of: dict[int, int], n: int, preds, gts, m: MatchResult):
    for pi, gi in m.tp_pairs:  # noqa: B007
        i = idx_of.get(gts[gi].class_id)
        if i is not None:
            cm[i, i] += 1
    for pi, gi in m.miscls_pairs:
        ig = idx_of.get(gts[gi].class_id)
        ip = idx_of.get(preds[pi].class_id)
        if ig is not None and ip is not None:
            cm[ig, ip] += 1
    for pi in m.fp_idx:
        ip = idx_of.get(preds[pi].class_id)
        if ip is not None:
            cm[n, ip] += 1  # GT background -> predicted as a class
    for gi in m.fn_idx:
        ig = idx_of.get(gts[gi].class_id)
        if ig is not None:
            cm[ig, n] += 1  # GT class -> not detected


def confusion_matrix_from_matches(
    matches: Iterable[tuple[list[Detection], list[Detection], MatchResult]],
    class_ids: list[int],
) -> np.ndarray:
    """Matrix (N+1)x(N+1) over matches that were already decided."""
    n = len(class_ids)
    cm = np.zeros((n + 1, n + 1), dtype=int)
    idx_of = {c: i for i, c in enumerate(class_ids)}
    for preds, gts, match in matches:
        _add_to_matrix(cm, idx_of, n, preds, gts, match)
    return cm


def confusion_matrix(
    all_preds: list[list[Detection]],
    all_gts: list[list[Detection]],
    class_ids: list[int],
    iou_thr: float = 0.5,
    use_mask_iou: bool = False,
) -> np.ndarray:
    """Matrix (N+1)x(N+1). Last row/col = background (FN/FP)."""
    return confusion_matrix_from_matches(
        (
            (preds, gts, match_image(preds, gts, iou_thr, use_mask_iou=use_mask_iou))
            for preds, gts in zip(all_preds, all_gts)  # noqa: B905
        ),
        class_ids,
    )
