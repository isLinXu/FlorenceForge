"""Counterfactual evidence faithfulness scoring for GQA evaluation (R2).

Measures whether a model's predictions genuinely depend on tool-acquired
evidence by pairing original-evidence predictions against counterfactual
(ablated, corrupted, or swapped) evidence predictions on the exact same
question IDs.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Dict, List

from .gqa_dataset import normalize_gqa_answer


def _index_by_question(rows: Sequence[Mapping[str, Any]], label: str) -> Dict[str, Mapping[str, Any]]:
    indexed: Dict[str, Mapping[str, Any]] = {}
    for row in rows:
        qid = str(row.get("question_id") or "").strip()
        if not qid:
            raise ValueError(f"{label} record is missing question_id")
        if qid in indexed:
            raise ValueError(f"Duplicate question_id {qid!r} in {label} records")
        indexed[qid] = row
    return indexed


def _classify_pair(orig_correct: bool, cf_correct: bool, changed: bool) -> str:
    if orig_correct and not cf_correct:
        return "faithful_drop"
    if orig_correct and cf_correct:
        return "changed_still_correct" if changed else "shortcut_invariant"
    if not orig_correct and cf_correct:
        return "cf_improved"
    return "changed_still_wrong" if changed else "unchanged_wrong"


def evaluate_counterfactual_faithfulness(
    original_rows: Sequence[Mapping[str, Any]],
    counterfactual_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compute paired counterfactual evidence faithfulness metrics.

    Args:
        original_rows: Prediction records under original evidence.
        counterfactual_rows: Prediction records under counterfactual evidence.

    Returns:
        Dictionary with aggregate faithfulness rates, EM deltas, outcome counts,
        and per-question classifications.
    """
    orig_map = _index_by_question(original_rows, "original")
    cf_map = _index_by_question(counterfactual_rows, "counterfactual")

    if not orig_map:
        raise ValueError("original_rows must not be empty")
    if set(orig_map.keys()) != set(cf_map.keys()):
        missing_cf = sorted(set(orig_map.keys()) - set(cf_map.keys()))
        extra_cf = sorted(set(cf_map.keys()) - set(orig_map.keys()))
        raise ValueError(
            f"Mismatched question_id sets (missing_in_cf={missing_cf[:5]}, extra_in_cf={extra_cf[:5]})"
        )

    ordered_ids = [str(row["question_id"]).strip() for row in original_rows]
    per_question: List[Dict[str, Any]] = []
    counts: Counter[str] = Counter()
    changed_count = 0
    orig_correct_total = 0
    cf_correct_total = 0

    for qid in ordered_ids:
        orig = orig_map[qid]
        cf = cf_map[qid]

        orig_norm = normalize_gqa_answer(orig.get("prediction"))
        cf_norm = normalize_gqa_answer(cf.get("prediction"))
        changed = orig_norm != cf_norm
        if changed:
            changed_count += 1

        orig_correct = bool(orig.get("correct"))
        cf_correct = bool(cf.get("correct"))
        orig_correct_total += int(orig_correct)
        cf_correct_total += int(cf_correct)

        outcome = _classify_pair(orig_correct, cf_correct, changed)
        counts[outcome] += 1
        per_question.append(
            {
                "question_id": qid,
                "original_prediction": orig.get("prediction"),
                "counterfactual_prediction": cf.get("prediction"),
                "prediction_changed": changed,
                "original_correct": orig_correct,
                "counterfactual_correct": cf_correct,
                "outcome": outcome,
            }
        )

    total = len(ordered_ids)
    em_orig = orig_correct_total / total
    em_cf = cf_correct_total / total

    faithful_drop_count = counts["faithful_drop"]
    shortcut_invariant_count = counts["shortcut_invariant"]

    return {
        "total_pairs": total,
        "em_original": em_orig,
        "em_counterfactual": em_cf,
        "em_delta": em_cf - em_orig,
        "prediction_flip_count": changed_count,
        "prediction_flip_rate": changed_count / total,
        "original_correct_count": orig_correct_total,
        "counterfactual_correct_count": cf_correct_total,
        "faithful_drop_count": faithful_drop_count,
        "faithful_drop_rate": (
            faithful_drop_count / orig_correct_total if orig_correct_total > 0 else None
        ),
        "shortcut_invariant_count": shortcut_invariant_count,
        "shortcut_invariant_rate": (
            shortcut_invariant_count / orig_correct_total if orig_correct_total > 0 else None
        ),
        "cf_improved_count": counts["cf_improved"],
        "outcome_counts": dict(counts),
        "per_question": per_question,
    }
