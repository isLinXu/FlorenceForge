"""Tests for paired comparisons across same-named GQA condition arms."""

import json

import pytest

from florence_forge.evaluation.gqa_conditions import compare_condition_shards


def _write_shard(path, *, correct, fault_rate=0.0, max_new_tokens=16, reverse=False):
    path.mkdir(parents=True)
    ids = ["q1", "q2", "q3"]
    if reverse:
        ids.reverse()
    rows = []
    for index, question_id in enumerate(ids):
        rows.append({
            "question_id": question_id,
            "mode": "fixed_pipeline",
            "comparison_mode": "fixed_pipeline:retry",
            "recovery_strategy": "retry",
            "normalized_gold": "yes",
            "correct": correct[index],
            "model_calls": 4,
            "latency_seconds": 1.0,
            "fault_recovery": {"fault_injection_count": int(fault_rate), "recovered_fault_count": int(fault_rate)},
        })
    (path / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    manifest = {
        "config": {
            "seed": 42,
            "max_model_calls": 5,
            "max_new_tokens": max_new_tokens,
            "num_beams": 1,
            "max_retries": 1,
            "fault_rate": fault_rate,
            "fault_type": "error",
            "fault_seed": 42,
            "fault_tools": ["DETAILED_CAPTION"],
            "fault_first_attempt_only": True,
            "bootstrap_samples": 50,
            "confidence_level": 0.95,
            "bootstrap_seed": 42,
        },
        "data": {"sha256": "questions", "sample_ids_sha256": "ordered-ids"},
    }
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_cross_condition_comparison_prefixes_same_arm_names(tmp_path):
    nofault = tmp_path / "nofault"
    fault = tmp_path / "fault"
    _write_shard(nofault, correct=[True, True, False])
    _write_shard(fault, correct=[True, False, False], fault_rate=1.0)

    result = compare_condition_shards(
        [("nofault", nofault), ("fault", fault)], tmp_path / "comparison"
    )

    assert list(result["comparison"]["modes"]) == [
        "nofault:fixed_pipeline:retry",
        "fault:fixed_pipeline:retry",
    ]
    delta = result["comparison"]["comparisons"][0]
    assert delta["delta_percentage_points"] == pytest.approx(-100 / 3)
    assert delta["baseline_only_correct"] == 1
    assert delta["candidate_only_correct"] == 0
    rows = [json.loads(line) for line in result["predictions_path"].read_text().splitlines()]
    assert rows[0]["source_comparison_mode"] == "fixed_pipeline:retry"
    assert rows[0]["condition"] == "nofault"
    manifest = json.loads(result["manifest_path"].read_text())
    assert manifest["fault_config_by_condition"][1]["fault_rate"] == 1.0


def test_cross_condition_rejects_different_question_order(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_shard(first, correct=[True, True, False])
    _write_shard(second, correct=[True, False, False], reverse=True)

    with pytest.raises(ValueError, match="ordered question IDs"):
        compare_condition_shards([("first", first), ("second", second)], tmp_path / "out")


def test_cross_condition_rejects_non_fault_config_change(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_shard(first, correct=[True, True, False])
    _write_shard(second, correct=[True, False, False], max_new_tokens=32)

    with pytest.raises(ValueError, match="changes non-fault settings"):
        compare_condition_shards([("first", first), ("second", second)], tmp_path / "out")


def test_cross_condition_requires_two_unique_labels(tmp_path):
    shard = tmp_path / "shard"
    _write_shard(shard, correct=[True, True, False])
    with pytest.raises(ValueError, match="At least two"):
        compare_condition_shards([("only", shard)], tmp_path / "out")
    with pytest.raises(ValueError, match="unique"):
        compare_condition_shards([("same", shard), ("same", shard)], tmp_path / "out")
