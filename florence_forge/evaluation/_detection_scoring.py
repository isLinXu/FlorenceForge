"""Shared box matching and sampled precision for detection evaluators."""

import numpy as np


def pairwise_iou(predictions, references):
    """Return the IoU matrix for continuous xyxy boxes in one image and class."""
    pred = np.asarray(predictions, dtype=float).reshape(-1, 4)
    ref = np.asarray(references, dtype=float).reshape(-1, 4)
    top_left = np.maximum(pred[:, None, :2], ref[:, :2])
    bottom_right = np.minimum(pred[:, None, 2:], ref[:, 2:])
    intersection = np.maximum(bottom_right - top_left, 0).prod(axis=2)
    pred_area = np.maximum(pred[:, 2:] - pred[:, :2], 0).prod(axis=1)
    ref_area = np.maximum(ref[:, 2:] - ref[:, :2], 0).prod(axis=1)
    union = pred_area[:, None] + ref_area - intersection
    return np.divide(
        intersection, union, out=np.zeros_like(intersection), where=union > 0
    )


def match_boxes(ious, threshold, ignored=None, reusable=None):
    """Match confidence-ordered predictions to available GT, preferring scored GT.

    Return a reference index for each prediction, or -1 for an unmatched box.
    Only explicitly reusable ignored annotations can absorb multiple detections.
    """
    count = ious.shape[1]
    ignored = (
        np.zeros(count, dtype=bool)
        if ignored is None
        else np.asarray(ignored, dtype=bool)
    )
    available = np.ones(count, dtype=bool)
    matches = np.full(len(ious), -1, dtype=int)
    for index, overlaps in enumerate(ious):
        eligible = available & (overlaps >= threshold)
        candidates = np.flatnonzero(eligible & ~ignored)
        if not candidates.size:
            candidates = np.flatnonzero(eligible & ignored)
        if candidates.size:
            # COCO resolves equal IoUs in favor of the later reference.
            candidates = candidates[::-1]
            best = candidates[np.argmax(overlaps[candidates])]
            matches[index] = best
            if reusable is None or not reusable[best]:
                available[best] = False
    return matches


def sampled_ap(precision, recall, points=11):
    """Mean interpolated precision on equally spaced recall levels, without sentinels."""
    if not len(recall):
        return 0.0
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, np.linspace(0, 1, points), side="left")
    return float(envelope[indices[indices < len(recall)]].sum() / points)
