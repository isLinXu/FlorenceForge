"""Offline tests for resumable answer-only E7 replay."""

import hashlib
import json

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


def _row(question_id, prediction, error=None):
    return {
        "question_id": question_id,
        "image_id": "image-" + question_id,
        "question": "Is it standing?",
        "gold": "yes",
        "prediction": prediction,
        "normalized_gold": "yes",
        "normalized_prediction": prediction,
        "correct": False,
        "mode": "fixed_pipeline",
        "recovery_strategy": "retry",
        "comparison_mode": "fixed_pipeline:retry",
        "difficulty": "2",
        "structured_steps": 2,
        "result": {"final_answer": "description: a cabin"},
        "trajectory": [{"tool_call": {"task_name": "DETAILED_CAPTION"}, "raw_output": "a cabin"}],
        "transcript": "frozen",
        "orchestrator_success": not error,
        "fault_injections": [],
        "fault_recovery": {"fault_injection_count": 0, "recovered_fault_count": 0},
        "error": error,
        "error_origin": "external_execution_deadline" if error else None,
        "latency_seconds": 3.0,
        "tool_calls": 1,
        "model_calls": 2,
        "retries": 0,
        "cost_metrics": {"actual_model_forward_calls": 2},
    }


def test_replay_freezes_trajectory_preserves_source_error_and_resumes(tmp_path):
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
            "semantic": [{}, {}],
            "types": {"structural": "verify"},
        }
    data = tmp_path / "questions.json"
    data.write_text(json.dumps(records), encoding="utf-8")
    source = tmp_path / "source"
    source.mkdir()
    source_rows = [_row("q1", "The cabin is standing."), _row("q2", "", "TimeoutError: deadline")]
    (source / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in source_rows), encoding="utf-8")
    (source / "manifest.json").write_text(json.dumps({
        "config": {"seed": 42, "max_model_calls": 5, "max_retries": 1, "num_beams": 1},
        "data": {"sha256": hashlib.sha256(data.read_bytes()).hexdigest(), "sample_ids_sha256": "ids"},
    }), encoding="utf-8")

    output = tmp_path / "replay"
    tracker = FakeTracker()
    result = replay_gqa_final_answers(tracker, data, source, output, image_root=image_root)
    rows = [json.loads(line) for line in result["predictions_path"].read_text().splitlines()]

    assert len(tracker.calls) == 1
    assert tracker.calls[0]["text_input"].startswith("Answer with exactly one allowed answer: yes or no.")
    assert rows[0]["prediction"] == "yes" and rows[0]["correct"] is True
    assert rows[0]["source_prediction"] == "The cabin is standing."
    assert rows[0]["trajectory"] == source_rows[0]["trajectory"]
    assert rows[0]["model_calls"] == 1 and rows[0]["cost_metrics"]["generated_tokens_actual"] == 2
    assert rows[1]["replay_status"] == "source_error_preserved"
    assert rows[1]["model_calls"] == 0 and rows[1]["cost_metrics"]["actual_model_forward_calls"] is None
    assert result["interface_metrics"]["candidate_question_type"]["format_valid_count"] == 1
    assert result["interface_metrics"]["candidate_only_correct_count"] == 1

    resumed_tracker = FakeTracker()
    replay_gqa_final_answers(resumed_tracker, data, source, output, image_root=image_root)
    assert resumed_tracker.calls == []
    assert len(resumed_tracker.events) == 1


def test_replay_rejects_different_data_hash(tmp_path):
    data = tmp_path / "questions.json"
    data.write_text("{}", encoding="utf-8")
    source = tmp_path / "source"
    source.mkdir()
    (source / "predictions.jsonl").write_text("", encoding="utf-8")
    (source / "manifest.json").write_text(json.dumps({"data": {"sha256": "different"}}), encoding="utf-8")
    image_root = tmp_path / "images"
    image_root.mkdir()
    try:
        replay_gqa_final_answers(FakeTracker(), data, source, tmp_path / "out", image_root=image_root)
    except ValueError as exc:
        assert "data hash" in str(exc)
    else:
        raise AssertionError("Expected a source/data hash mismatch")
