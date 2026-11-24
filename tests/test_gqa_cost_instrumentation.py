"""Tests for runtime generation-cost measurement and event attachment."""

import json

import pytest
import torch

from florence_forge.evaluation.gqa_cost_instrumentation import (
    GenerationCostTracker,
    attach_cost_events,
)


class _InternalBackend:
    ARCHITECTURE_TYPE = "decoder_only"
    device = "cpu"

    def __init__(self):
        self.original_generate = self.generate

    def generate(self, *, input_ids, **kwargs):
        return torch.zeros((1, input_ids.shape[-1] + 5), dtype=torch.long)


class _Model:
    def __init__(self):
        self._backend = _InternalBackend()

    def generate(self):
        return self._backend.generate(input_ids=torch.zeros((1, 3), dtype=torch.long))


class _Adapter:
    def __init__(self):
        self.model = _Model()
        self.requires_detection_query = True

    def predict_task(self, **kwargs):
        return self.model.generate()


def test_tracker_reads_returned_sequence_and_restores_generate():
    adapter = _Adapter()
    original = adapter.model._backend.generate
    tracker = GenerationCostTracker(adapter, measure_memory=False)

    tracker.predict_task(images=None, task_name="VQA", text_input="question")

    assert tracker.events[0]["generated_tokens_actual"] == 5
    assert tracker.events[0]["generation_calls_observed"] == 1
    assert tracker.events[0]["peak_memory_bytes"] is None
    assert tracker.requires_detection_query is True
    assert adapter.model._backend.generate == original


def test_tracker_labels_process_rss_scope():
    tracker = GenerationCostTracker(
        _Adapter(), measure_memory=True, memory_sampling_interval_seconds=0.001
    )

    tracker.predict_task(images=None, task_name="VQA")

    event = tracker.events[0]
    assert event["peak_memory_bytes"] > 0
    assert event["peak_memory_scope"] == "process_rss_sampled"
    assert event["device_memory_allocated_before_bytes"] is None


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_attach_cost_events_aggregates_per_question(tmp_path):
    predictions = tmp_path / "predictions.jsonl"
    events = tmp_path / "cost_events.jsonl"
    manifest = tmp_path / "manifest.json"
    _write_jsonl(predictions, [
        {"question_id": "q1", "model_calls": 1, "fault_recovery": {"fault_injection_count": 0}},
        {"question_id": "q2", "model_calls": 3, "fault_recovery": {"fault_injection_count": 1}},
    ])
    _write_jsonl(events, [
        {"sequence": 0, "generated_tokens_actual": 5, "peak_memory_bytes": 100, "peak_memory_scope": "process_rss_sampled", "latency_seconds": 1.0},
        {"sequence": 1, "generated_tokens_actual": 6, "peak_memory_bytes": 200, "peak_memory_scope": "process_rss_sampled", "latency_seconds": 1.5},
        {"sequence": 2, "generated_tokens_actual": 7, "peak_memory_bytes": 300, "peak_memory_scope": "process_rss_sampled", "latency_seconds": 2.0},
    ])
    manifest.write_text(json.dumps({"artifacts": {}}), encoding="utf-8")

    attach_cost_events(predictions, events, manifest)

    rows = [json.loads(line) for line in predictions.read_text().splitlines()]
    assert rows[0]["cost_metrics"]["generated_tokens_actual"] == 5
    assert rows[1]["cost_metrics"]["generated_tokens_actual"] == 13
    assert rows[1]["cost_metrics"]["peak_memory_bytes"] == 300
    assert rows[1]["cost_metrics"]["generation_latency_seconds"] == 3.5
    assert rows[1]["cost_metrics"]["cost_event_sequences"] == [1, 2]
    saved_manifest = json.loads(manifest.read_text())
    assert saved_manifest["cost_measurement"]["events_attached"] == 3
    assert saved_manifest["artifacts"]["cost_events"] == "cost_events.jsonl"


def test_attach_cost_events_rejects_unused_events_without_rewrite(tmp_path):
    predictions = tmp_path / "predictions.jsonl"
    events = tmp_path / "cost_events.jsonl"
    manifest = tmp_path / "manifest.json"
    _write_jsonl(predictions, [
        {"question_id": "q1", "model_calls": 1, "fault_recovery": {"fault_injection_count": 0}}
    ])
    _write_jsonl(events, [
        {"sequence": 0, "generated_tokens_actual": 5},
        {"sequence": 1, "generated_tokens_actual": 6},
    ])
    manifest.write_text(json.dumps({"artifacts": {}}), encoding="utf-8")
    before = predictions.read_text()

    with pytest.raises(ValueError, match="Unused cost events"):
        attach_cost_events(predictions, events, manifest)

    assert predictions.read_text() == before
