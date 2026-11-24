"""Offline tests for E6 Oracle-context replay over the frozen E7 arm."""

import hashlib
import json

import pytest
from PIL import Image

from florence_forge.evaluation.gqa_answer_replay import replay_gqa_final_answers


class FakeTracker:
    def __init__(self):
        self.events = []
        self.calls = []

    def predict_task(self, **kwargs):
        self.calls.append(kwargs)
        self.events.append({
            "sequence": len(self.events),
            "task_name": "VQA",
            "text_input": kwargs["text_input"],
            "generated_tokens_actual": 2,
            "peak_memory_bytes": 100,
            "peak_memory_scope": "process_rss_sampled",
            "latency_seconds": 0.25,
            "error": None,
        })
        return "yes"

    def write_events(self, path):
        path.write_text("".join(json.dumps(event) + "\n" for event in self.events), encoding="utf-8")


def _source_row(question_id, prediction, error=None):
    return {
        "question_id": question_id,
        "image_id": "image-" + question_id,
        "question": "Is it standing?",
        "gold": "yes",
        "prediction": prediction,
        "normalized_gold": "yes",
        "normalized_prediction": prediction,
        "correct": prediction == "yes" and not error,
        "mode": "fixed_pipeline",
        "comparison_mode": "fixed_pipeline:retry",
        "result": {"final_answer": "description: raw tool evidence"},
        "trajectory": [{"raw_output": "frozen"}],
        "difficulty": "1",
        "structured_steps": 1,
        "fault_recovery": {"fault_injection_count": 0, "recovered_fault_count": 0},
        "error": error,
        "error_origin": "external_execution_deadline" if error else None,
    }


def _evidence(question_id, text="Object 1 (cabin): attributes=standing."):
    record = {
        "schema_version": 1,
        "question_id": question_id,
        "image_id": "image-" + question_id,
        "input_policy": {"gold_answer_used": False, "whole_graph_fallback": False},
        "coverage": {
            "operation_count": 1,
            "mapped_operation_count": 1,
            "unresolved_operation_count": 0,
            "node_count": 1,
            "edge_count": 0,
        },
        "evidence_text": text,
    }
    payload = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    record["evidence_sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return record


def _fixture(tmp_path):
    image_root = tmp_path / "images"
    image_root.mkdir()
    records = {}
    for qid in ("q1", "q2"):
        Image.new("RGB", (8, 8)).save(image_root / f"image-{qid}.jpg")
        records[qid] = {
            "questionId": qid,
            "imageId": f"image-{qid}",
            "question": "Is it standing?",
            "answer": "yes",
            "semantic": [{}],
            "types": {"structural": "verify"},
        }
    data = tmp_path / "questions.json"
    data.write_text(json.dumps(records), encoding="utf-8")
    source = tmp_path / "source"
    source.mkdir()
    rows = [_source_row("q1", "no"), _source_row("q2", "", "TimeoutError: deadline")]
    (source / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (source / "manifest.json").write_text(json.dumps({
        "config": {
            "seed": 42,
            "answer_interface": "question_type",
            "max_new_tokens": 16,
            "num_beams": 1,
        },
        "data": {"sha256": hashlib.sha256(data.read_bytes()).hexdigest()},
    }), encoding="utf-8")
    evidence = tmp_path / "evidence.jsonl"
    evidence.write_text("".join(json.dumps(_evidence(qid)) + "\n" for qid in ("q1", "q2")), encoding="utf-8")
    return data, image_root, source, evidence


def test_oracle_replay_replaces_only_context_and_resumes(tmp_path):
    data, image_root, source, evidence = _fixture(tmp_path)
    output = tmp_path / "oracle"
    tracker = FakeTracker()
    result = replay_gqa_final_answers(
        tracker, data, source, output, image_root=image_root,
        oracle_evidence_path=evidence,
    )
    rows = [json.loads(line) for line in result["predictions_path"].read_text().splitlines()]
    assert len(tracker.calls) == 1
    prompt = tracker.calls[0]["text_input"]
    assert "Object 1 (cabin): attributes=standing." in prompt
    assert "raw tool evidence" not in prompt
    assert prompt.startswith("Answer with exactly one allowed answer: yes or no.")
    assert rows[0]["source_prediction"] == "no"
    assert rows[0]["prediction"] == "yes" and rows[0]["correct"] is True
    assert rows[0]["oracle_evidence"]["mode"] == "oracle_full"
    assert rows[0]["trajectory"] == [{"raw_output": "frozen"}]
    assert rows[1]["replay_status"] == "source_error_preserved"
    assert result["interface_metrics"]["baseline_e7_question_type"]["correct_count"] == 0
    assert result["interface_metrics"]["candidate_oracle_full"]["correct_count"] == 1
    manifest = json.loads(result["manifest_path"].read_text())
    assert manifest["analysis"].startswith("e6_oracle_full")
    assert manifest["oracle_evidence"]["sha256"] == hashlib.sha256(evidence.read_bytes()).hexdigest()

    resumed = FakeTracker()
    replay_gqa_final_answers(
        resumed, data, source, output, image_root=image_root,
        oracle_evidence_path=evidence,
    )
    assert resumed.calls == []


def test_oracle_replay_rejects_tampering_config_drift_and_resume_mix(tmp_path):
    data, image_root, source, evidence = _fixture(tmp_path)
    with pytest.raises(ValueError, match="decoding configuration"):
        replay_gqa_final_answers(
            FakeTracker(), data, source, tmp_path / "wrong-config",
            image_root=image_root, num_beams=2, oracle_evidence_path=evidence,
        )

    records = [json.loads(line) for line in evidence.read_text().splitlines()]
    records[0]["evidence_text"] = "tampered"
    evidence.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        replay_gqa_final_answers(
            FakeTracker(), data, source, tmp_path / "tampered",
            image_root=image_root, oracle_evidence_path=evidence,
        )

    evidence.write_text("".join(json.dumps(_evidence(qid)) + "\n" for qid in ("q1", "q2")), encoding="utf-8")
    output = tmp_path / "resume"
    replay_gqa_final_answers(
        FakeTracker(), data, source, output, image_root=image_root,
        oracle_evidence_path=evidence,
    )
    changed = _evidence("q1", "Object 999 (different): attributes=none.")
    evidence.write_text(
        json.dumps(changed) + "\n" + json.dumps(_evidence("q2")) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="different Oracle evidence"):
        replay_gqa_final_answers(
            FakeTracker(), data, source, output, image_root=image_root,
            oracle_evidence_path=evidence,
        )


def test_target_order_replay_has_e8_manifest_rows_and_metric_keys(tmp_path):
    data, image_root, source, _ = _fixture(tmp_path)
    evidence = tmp_path / "target-order-evidence.jsonl"
    records = []
    for question_id in ("q1", "q2"):
        record = _evidence(question_id)
        record["mode"] = "oracle_target_order"
        record["base_evidence_sha256"] = record["evidence_sha256"]
        record["terminal_query_object_ids"] = ["1"]
        record["fact_multiset_unchanged"] = True
        unsigned = {key: value for key, value in record.items() if key != "evidence_sha256"}
        payload = json.dumps(unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        record["evidence_sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        records.append(record)
    evidence.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")

    result = replay_gqa_final_answers(
        FakeTracker(), data, source, tmp_path / "target-order", image_root=image_root,
        oracle_evidence_path=evidence, evidence_mode="oracle_target_order",
    )
    rows = [json.loads(line) for line in result["predictions_path"].read_text().splitlines()]
    assert all(row["oracle_evidence"]["mode"] == "oracle_target_order" for row in rows)
    assert all(row["replay_context"] == "oracle_target_order" for row in rows)
    assert result["interface_metrics"]["baseline_oracle_full"]["sample_count"] == 2
    assert result["interface_metrics"]["candidate_oracle_target_order"]["correct_count"] == 1
    assert "baseline_e7_question_type" not in result["interface_metrics"]
    assert "candidate_oracle_full" not in result["interface_metrics"]
    manifest = json.loads(result["manifest_path"].read_text())
    assert manifest["analysis"] == "e8_oracle_target_order_final_vqa_replay_over_frozen_e6"
    assert manifest["oracle_evidence"]["mode"] == "oracle_target_order"
    assert manifest["oracle_evidence"]["sha256"] == hashlib.sha256(evidence.read_bytes()).hexdigest()
