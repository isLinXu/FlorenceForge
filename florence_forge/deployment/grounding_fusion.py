"""Fuse normalized grounding boxes using a second model as an image-level gate."""

from collections.abc import Mapping, Sequence
import math

from ..core.visual_primitives import validate_normalized_bbox
from ..evaluation._detection_scoring import pairwise_iou


def gated_box_fusion(base: Sequence[Mapping], gate: Sequence[Mapping], *, iou_threshold: float = 0.5):
    """Keep gate boxes and add non-overlapping same-label base boxes if the gate is nonempty.

    Each detection must contain a nonempty ``label`` and an integer ``bbox`` in
    the project's normalized 0–999 xyxy coordinate system. Inputs are not mutated.
    """
    if not math.isfinite(iou_threshold) or not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be finite and between 0 and 1")
    for detection in [*base, *gate]:
        if not isinstance(detection, Mapping) or not isinstance(detection.get("label"), str):
            raise ValueError("each detection requires a string label")
        bbox = detection.get("bbox")
        if (not detection["label"].strip() or not isinstance(bbox, (list, tuple))
                or any(isinstance(value, bool) or not isinstance(value, int) for value in bbox)
                or not validate_normalized_bbox(bbox)):
            raise ValueError("each detection requires a label and a valid normalized bbox")
    if not gate:
        return []
    retained = [dict(detection) for detection in gate]
    for candidate in base:
        same_label = [item for item in retained if item["label"] == candidate["label"]]
        if same_label and (pairwise_iou([candidate["bbox"]], [item["bbox"] for item in same_label])[0]
                           >= iou_threshold).any():
            continue
        retained.append(dict(candidate))
    return retained


def rescue_box_fusion(base: Sequence[Mapping], gate: Sequence[Mapping], *, minimum_base_boxes: int,
                      iou_threshold: float = 0.5):
    """Use base boxes when the empty gate meets a fixed minimum proposal count."""
    if isinstance(minimum_base_boxes, bool) or not isinstance(minimum_base_boxes, int) or minimum_base_boxes < 1:
        raise ValueError("minimum_base_boxes must be a positive integer")
    if not gate and len(base) >= minimum_base_boxes:
        gated_box_fusion(base, (), iou_threshold=iou_threshold)
        return [dict(detection) for detection in base]
    return gated_box_fusion(base, gate, iou_threshold=iou_threshold)
