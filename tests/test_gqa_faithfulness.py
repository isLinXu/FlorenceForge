"""Unit tests for counterfactual evidence faithfulness scoring (R2)."""

import pytest

from florence_forge.evaluation.gqa_faithfulness import evaluate_counterfactual_faithfulness


@pytest.mark.unit
def test_faithfulness_metrics_and_classifications():
    original = [
        {"question_id": "q1", "prediction": "red", "correct": True},
        {"question_id": "q2", "prediction": "yes", "correct": True},
        {"question_id": "q3", "prediction": "dog", "correct": False},
        {"question_id": "q4", "prediction": "car", "correct": False},
    ]
    counterfactual = [
        {"question_id": "q1", "prediction": "blue", "correct": False},   # faithful_drop
        {"question_id": "q2", "prediction": "yes", "correct": True},     # shortcut_invariant
        {"question_id": "q3", "prediction": "cat", "correct": True},     # cf_improved
        {"question_id": "q4", "prediction": "car", "correct": False},    # unchanged_wrong
    ]

    report = evaluate_counterfactual_faithfulness(original, counterfactual)

    assert report["total_pairs"] == 4
    assert report["em_original"] == pytest.approx(0.5)
    assert report["em_counterfactual"] == pytest.approx(0.5)
    assert report["em_delta"] == pytest.approx(0.0)
    assert report["prediction_flip_count"] == 2
    assert report["prediction_flip_rate"] == pytest.approx(0.5)
    assert report["faithful_drop_count"] == 1
    assert report["faithful_drop_rate"] == pytest.approx(0.5)
    assert report["shortcut_invariant_count"] == 1
    assert report["shortcut_invariant_rate"] == pytest.approx(0.5)
    assert report["cf_improved_count"] == 1
    assert report["outcome_counts"]["unchanged_wrong"] == 1

    outcomes = {item["question_id"]: item["outcome"] for item in report["per_question"]}
    assert outcomes == {
        "q1": "faithful_drop",
        "q2": "shortcut_invariant",
        "q3": "cf_improved",
        "q4": "unchanged_wrong",
    }


@pytest.mark.unit
def test_faithfulness_rejects_mismatched_or_duplicate_ids():
    with pytest.raises(ValueError, match="empty"):
        evaluate_counterfactual_faithfulness([], [])

    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_counterfactual_faithfulness(
            [
                {"question_id": "q1", "prediction": "a", "correct": True},
                {"question_id": "q1", "prediction": "b", "correct": False},
            ],
            [{"question_id": "q1", "prediction": "a", "correct": True}],
        )

    with pytest.raises(ValueError, match="Mismatched"):
        evaluate_counterfactual_faithfulness(
            [{"question_id": "q1", "prediction": "a", "correct": True}],
            [{"question_id": "q2", "prediction": "a", "correct": True}],
        )
