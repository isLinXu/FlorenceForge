"""Tests for exact call accounting and honest missing-cost coverage."""

import json

import pytest

from florence_forge.evaluation.gqa_cost import build_gqa_cost_ledger


def _write_shard(path, *, measured=False):
    path.mkdir(parents=True)
    row = {
        "question_id": "q1",
        "image_id": "i1",
        "comparison_mode": "fixed_pipeline:corrective",
        "normalized_gold": "yes",
        "correct": True,
        "model_calls": 4,
        "latency_seconds": 2.0,
        "fault_recovery": {"fault_injection_count": 1, "recovered_fault_count": 1},
        "fault_injections": [{"sub_task_index": 1, "step_attempt": 1}],
        "trajectory": [
            {
                "sub_task_index": 0,
                "action_history": [{"attempt": 1, "backend_kwargs": {"num_beams": 1}}],
            },
            {
                "sub_task_index": 1,
                "action_history": [
                    {"attempt": 1, "backend_kwargs": {"num_beams": 1}},
                    {"attempt": 2, "backend_kwargs": {"num_beams": 2}},
                ],
            },
        ],
    }
    if measured:
        row["cost_metrics"] = {
            "generated_tokens_actual": 23,
            "peak_memory_bytes": 123456,
            "peak_memory_scopes": ["process_rss_sampled"],
        }
    (path / "predictions.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (path / "manifest.json").write_text(json.dumps({"config": {"num_beams": 1}}), encoding="utf-8")


def test_cost_ledger_subtracts_injected_call_and_counts_real_beams(tmp_path):
    shard = tmp_path / "shard"
    _write_shard(shard)

    result = build_gqa_cost_ledger([("fault", shard)], tmp_path / "ledger")

    summary = result["ledger"]["conditions"][0]
    assert summary["logical_model_calls_total"] == 4
    assert summary["injected_calls_without_model_forward_total"] == 1
    assert summary["actual_model_forward_calls_total"] == 3
    assert summary["beam_call_units_total"] == 4
    assert summary["generated_tokens_actual_total"] is None
    assert summary["generated_tokens_coverage"] == "0/1"
    assert summary["peak_memory_bytes"] is None
    row = json.loads(result["rows_path"].read_text())
    assert row["tool_forward_calls"] == 2
    assert row["final_vqa_forward_calls"] == 1
    assert "not FLOPs" in result["markdown_path"].read_text()


def test_cost_ledger_uses_measured_metrics_only_when_complete(tmp_path):
    shard = tmp_path / "measured"
    _write_shard(shard, measured=True)

    result = build_gqa_cost_ledger([("measured", shard)], tmp_path / "ledger")

    summary = result["ledger"]["conditions"][0]
    assert summary["generated_tokens_actual_total"] == 23
    assert summary["generated_tokens_coverage"] == "1/1"
    assert summary["peak_memory_bytes"] == 123456
    assert summary["peak_memory_coverage"] == "1/1"
    assert summary["peak_memory_scopes"] == ["process_rss_sampled"]


def test_cost_ledger_rejects_inconsistent_trajectory_calls(tmp_path):
    shard = tmp_path / "broken"
    _write_shard(shard)
    row = json.loads((shard / "predictions.jsonl").read_text())
    row["model_calls"] = 2
    (shard / "predictions.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Trajectory exceeds model call count"):
        build_gqa_cost_ledger([("broken", shard)], tmp_path / "ledger")
