"""Regression tests for GQA arm and batch artifact merging."""

import importlib.util
import json
from pathlib import Path

import pytest


module_path = Path(__file__).resolve().parents[1] / "scripts" / "merge_gqa_shards.py"
spec = importlib.util.spec_from_file_location("merge_gqa_shards", module_path)
assert spec and spec.loader
merge_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(merge_module)
merge_shards = merge_module.merge_shards


def _write_shard(path, question_ids):
    path.mkdir(parents=True)
    rows = []
    for question_id in question_ids:
        rows.append({
            "question_id": question_id,
            "mode": "fixed_pipeline",
            "comparison_mode": "fixed_pipeline",
            "recovery_strategy": "retry",
            "normalized_gold": "yes",
            "prediction": "yes",
            "correct": True,
            "difficulty": "unknown",
            "error": None,
            "latency_seconds": 1.0,
            "model_calls": 3,
            "retries": 0,
            "fault_recovery": {
                "fault_injection_count": 0,
                "recovered_fault_count": 0,
            },
        })
    (path / "predictions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    manifest = {
        "config": {
            "max_samples": None,
            "seed": 42,
            "bootstrap_samples": 20,
            "confidence_level": 0.95,
            "bootstrap_seed": 42,
        },
        "data": {"sample_ids_sha256": "-".join(question_ids)},
    }
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_batch_merge_allows_disjoint_ids_and_normalizes_arm_name(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_shard(first, ["q1"])
    _write_shard(second, ["q2"])

    result = merge_shards(
        [first, second], tmp_path / "merged", require_aligned_samples=False
    )

    rows = [json.loads(line) for line in result["predictions_path"].read_text().splitlines()]
    assert [row["question_id"] for row in rows] == ["q1", "q2"]
    assert {row["comparison_mode"] for row in rows} == {"fixed_pipeline:retry"}
    assert result["comparison"]["sample_count"] == 2


def test_aligned_arm_merge_still_rejects_disjoint_ids(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_shard(first, ["q1"])
    _write_shard(second, ["q2"])

    with pytest.raises(ValueError, match="same ordered sample IDs"):
        merge_shards([first, second], tmp_path / "must-not-merge")
