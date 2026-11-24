"""Tests for paired bootstrap analysis and automatic GQA comparison reports."""

import json

import pytest

from florence_forge.evaluation.gqa_comparison import (
    compare_gqa_predictions,
    render_gqa_comparison_markdown,
    write_gqa_comparison,
)


def _rows(direct, agentic):
    rows = []
    for index, (direct_correct, agentic_correct) in enumerate(zip(direct, agentic)):
        qid = f"q{index}"
        for mode, correct in (("direct", direct_correct), ("agentic", agentic_correct)):
            rows.append(
                {
                    "question_id": qid,
                    "mode": mode,
                    "normalized_gold": "answer",
                    "correct": bool(correct),
                    "model_calls": 1 if mode == "direct" else 3,
                    "latency_seconds": 0.5 if mode == "direct" else 1.5,
                }
            )
    return rows


def test_paired_bootstrap_reports_em_delta_discordance_and_cost():
    rows = _rows(
        [True, True, False, False, False, False, False, False],
        [True, False, True, True, False, False, False, False],
    )

    result = compare_gqa_predictions(rows, bootstrap_samples=500, seed=13)

    assert result["sample_count"] == 8
    assert result["modes"]["direct"]["exact_match"] == 0.25
    assert result["modes"]["agentic"]["exact_match"] == 0.375
    comparison = result["comparisons"][0]
    assert comparison["baseline"] == "direct"
    assert comparison["candidate"] == "agentic"
    assert comparison["delta_percentage_points"] == pytest.approx(12.5)
    assert comparison["baseline_only_correct"] == 1
    assert comparison["candidate_only_correct"] == 2
    assert comparison["both_correct"] == 1
    assert comparison["neither_correct"] == 4
    assert comparison["delta_model_calls_mean"] == 2
    assert comparison["delta_latency_seconds_mean"] == 1
    interval = comparison["delta_exact_match_ci"]
    assert interval["lower"] <= comparison["delta_exact_match"] <= interval["upper"]
    assert result["small_sample_warning"] is True


def test_bootstrap_is_deterministic_and_markdown_is_paper_ready():
    rows = _rows([True, False, False], [True, True, False])
    first = compare_gqa_predictions(rows, bootstrap_samples=200, seed=7)
    second = compare_gqa_predictions(rows, bootstrap_samples=200, seed=7)

    assert first == second
    report = render_gqa_comparison_markdown(first)
    assert "# GQA Paired Comparison Report" in report
    assert "Candidate - Baseline" in report
    assert "Small-sample warning" in report
    assert "+33.33" in report


def test_write_comparison_creates_json_and_markdown(tmp_path):
    rows = _rows([True, False], [True, True])
    output = write_gqa_comparison(rows, tmp_path, bootstrap_samples=100, seed=3)

    saved = json.loads(output["json_path"].read_text(encoding="utf-8"))
    assert saved == output["comparison"]
    assert output["markdown_path"].read_text(encoding="utf-8").startswith("# GQA")


def test_constant_scores_produce_degenerate_interval():
    rows = _rows([True, True, True], [True, True, True])
    result = compare_gqa_predictions(rows, bootstrap_samples=50)
    assert result["modes"]["direct"]["exact_match_ci"] == {"lower": 1.0, "upper": 1.0}
    assert result["comparisons"][0]["delta_exact_match_ci"] == {"lower": 0.0, "upper": 0.0}
    assert result["comparisons"][0]["ci_excludes_zero"] is False


def test_mismatched_question_ids_fail_instead_of_unpaired_comparison():
    rows = _rows([True, False], [True, True])
    rows[-1]["question_id"] = "other"
    with pytest.raises(ValueError, match="identical question IDs"):
        compare_gqa_predictions(rows, bootstrap_samples=10)


def test_duplicate_question_ids_fail():
    rows = _rows([True], [True])
    rows.append(dict(rows[0]))
    with pytest.raises(ValueError, match="Duplicate question ID"):
        compare_gqa_predictions(rows, bootstrap_samples=10)


def test_inconsistent_gold_answers_fail():
    rows = _rows([True], [True])
    rows[1]["normalized_gold"] = "different"
    with pytest.raises(ValueError, match="inconsistent normalized gold"):
        compare_gqa_predictions(rows, bootstrap_samples=10)


def test_comparison_mode_separates_recovery_variants_of_one_base_mode():
    rows = _rows([True, False], [True, True])
    for row in rows:
        row["mode"] = "fixed_pipeline"
        row["comparison_mode"] = (
            "fixed_pipeline:retry"
            if row["model_calls"] == 1
            else "fixed_pipeline:corrective"
        )

    result = compare_gqa_predictions(rows, bootstrap_samples=50)

    assert list(result["modes"]) == [
        "fixed_pipeline:retry",
        "fixed_pipeline:corrective",
    ]
    assert result["comparisons"][0]["delta_percentage_points"] == 50.0


def test_single_mode_has_ci_but_no_fake_comparison():
    rows = [row for row in _rows([True, False], [True, True]) if row["mode"] == "direct"]
    result = compare_gqa_predictions(rows, bootstrap_samples=50)
    assert list(result["modes"]) == ["direct"]
    assert result["comparisons"] == []
    assert "no pairwise delta" in render_gqa_comparison_markdown(result)


@pytest.mark.parametrize(
    "kwargs",
    [{"bootstrap_samples": 0}, {"confidence_level": 0}, {"confidence_level": 1}],
)
def test_invalid_bootstrap_configuration_fails(kwargs):
    with pytest.raises(ValueError):
        compare_gqa_predictions(_rows([True], [True]), **kwargs)
