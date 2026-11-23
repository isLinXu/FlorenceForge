"""Numeric comparisons for evaluator and benchmark reports."""

from __future__ import annotations

from math import isfinite
from numbers import Real


# Only these bounded quality measures can contribute to a benchmark score.
_QUALITY_METRICS = {
    "accuracy",
    "character_accuracy",
    "word_accuracy",
    "exact_match",
    "exact_match_ratio",
    "precision",
    "recall",
    "f1",
    "ap",
    "map",
    "iou",
    "mean_iou",
    "dice",
    "mean_dice",
    "map_50",
    "map_75",
    "map_small",
    "map_medium",
    "map_large",
    "overall_map",
    "mean_ap",
    "bleu",
    "bleu_1",
    "bleu_2",
    "bleu_3",
    "bleu_4",
    "rouge",
    "rouge_l",
    "word_overlap",
    "structured_precision",
    "structured_recall",
    "micro_precision",
    "micro_recall",
    "micro_f1",
    "vp_format_valid_ratio",
    "vp_coordinate_valid_ratio",
    "vp_box_count_exact_match",
    "structured_vp_format_valid_ratio",
    "structured_vp_box_count_exact_match",
    *(
        f"{rouge}_{stat}"
        for rouge in ("rouge1", "rouge2", "rougel")
        for stat in ("f1", "precision", "recall")
    ),
}
_LOWER_IS_BETTER = {"edit_distance", "loss", "cer", "wer"}


def finite_number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def metric_direction(name):
    key = name.lower().removeprefix("avg_")
    if key in _QUALITY_METRICS or key == "cider":
        return 1
    if key in _LOWER_IS_BETTER:
        return -1
    return 0


def quality_scores(metrics):
    """Extract normalized quality scores from scalar or benchmark mean metrics."""
    scores = []
    for name, value in metrics.items():
        value = value.get("mean") if isinstance(value, dict) else value
        if (
            name.lower().removeprefix("avg_") in _QUALITY_METRICS
            and finite_number(value)
            and 0 <= value <= 1
        ):
            scores.append(float(value))
    return scores


def compare_metrics(current, baseline):
    """Compare shared finite measurements, keeping signed deltas in original units."""
    changes = {}
    for name, value in current.items():
        previous = baseline.get(name)
        value = value.get("mean") if isinstance(value, dict) else value
        previous = previous.get("mean") if isinstance(previous, dict) else previous
        if not finite_number(value) or not finite_number(previous):
            continue
        value, previous = float(value), float(previous)
        delta = value - previous
        direction = metric_direction(name)
        if not delta:
            status = "unchanged"
        elif not direction:
            status = "unclassified"
        else:
            status = "improved" if delta * direction > 0 else "regressed"
        changes[name] = {
            "current": value,
            "baseline": previous,
            "absolute": delta,
            "relative": delta / abs(previous) if previous else None,
            "status": status,
        }
    return changes
