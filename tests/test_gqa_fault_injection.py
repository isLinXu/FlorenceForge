"""Tests for deterministic tool faults and budgeted recovery measurements."""

import json

import pytest
from PIL import Image

from florence_forge.evaluation.agentic_gqa_benchmark import GQARunConfig, run_gqa_benchmark
from florence_forge.evaluation.gqa_fault_injection import (
    FaultInjectionBackend,
    InjectedToolError,
    annotate_fault_recovery,
    summarize_fault_recovery,
)


class Backend:
    def __init__(self):
        self.calls = []

    def supports_task(self, task_name):
        return True

    def predict_task(self, images, task_name, text_input=None, **kwargs):
        self.calls.append(task_name)
        if task_name in {"OD", "DENSE_REGION_CAPTION"}:
            from florence_forge.core.visual_primitives import format_box

            return format_box([[10, 20, 30, 40]])
        if task_name == "VQA":
            return "yes"
        return "description"


def test_first_attempt_fault_is_deterministic_and_retry_can_succeed():
    def run_once():
        inner = Backend()
        backend = FaultInjectionBackend(
            inner, question_id="q1", fault_rate=1.0, seed=17
        )
        with pytest.raises(InjectedToolError):
            backend.predict_task(None, "OD")
        recovered = backend.predict_task(None, "OD")
        return recovered, backend.call_log, inner.calls

    first = run_once()
    second = run_once()
    assert first == second
    assert first[0].startswith("<|box|>")
    assert [event["fault_injected"] for event in first[1]] == [True, False]
    assert first[2] == ["OD"]


@pytest.mark.parametrize("fault_type", ["empty", "malformed"])
def test_nonexception_fault_types(fault_type):
    backend = FaultInjectionBackend(
        Backend(), question_id="q", fault_rate=1.0, fault_type=fault_type
    )
    output = backend.predict_task(None, "OD")
    assert output == ("" if fault_type == "empty" else "__MALFORMED_TOOL_OUTPUT__")


def test_tool_filter_and_final_vqa_are_not_injected():
    inner = Backend()
    backend = FaultInjectionBackend(
        inner, question_id="q", fault_rate=1.0, tools=["OD"]
    )
    assert backend.predict_task(None, "DETAILED_CAPTION") == "description"
    assert backend.predict_task(None, "VQA", "question") == "yes"
    with pytest.raises(InjectedToolError):
        backend.predict_task(None, "OD")


def test_recovery_annotation_requires_later_verified_attempt():
    call_log = [
        {"fault_injected": True, "task_name": "OD"},
        {"fault_injected": False, "task_name": "OD"},
        {"fault_injected": True, "task_name": "OCR"},
    ]
    steps = [
        {"sub_task_index": 0, "attempts": 2, "verified": True},
        {"sub_task_index": 1, "attempts": 1, "verified": False},
    ]
    events = annotate_fault_recovery(steps, call_log)
    assert [event["recovered"] for event in events] == [True, False]
    summary = summarize_fault_recovery(events)
    assert summary["fault_injection_count"] == 2
    assert summary["recovered_fault_count"] == 1
    assert summary["unrecovered_fault_count"] == 1
    assert summary["recovery_rate"] == 0.5


def _run_data(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    Image.new("RGB", (10, 10)).save(image_dir / "img.jpg")
    source = tmp_path / "questions.json"
    source.write_text(
        json.dumps([{
            "questionId": "q1",
            "imageId": "img",
            "question": "Is there a dog?",
            "answer": "yes",
            "operations": [{}],
        }]),
        encoding="utf-8",
    )
    return source, image_dir


def test_runner_recovers_first_attempt_faults_within_call_budget(tmp_path):
    source, image_root = _run_data(tmp_path)
    output = run_gqa_benchmark(
        Backend(),
        source,
        tmp_path / "run",
        image_root=image_root,
        config=GQARunConfig(
            modes=("fixed_pipeline",),
            max_model_calls=5,
            max_retries=1,
            fault_rate=1.0,
            fault_seed=9,
            bootstrap_samples=50,
        ),
    )
    row = json.loads(output["predictions_path"].read_text().strip())

    assert row["fault_recovery"]["fault_injection_count"] == 2
    assert row["fault_recovery"]["recovered_fault_count"] == 2
    assert row["fault_recovery"]["recovery_rate"] == 1.0
    assert row["retries"] == 2
    assert row["tool_calls"] == 4
    assert row["model_calls"] == 5
    assert all(event["recovered"] for event in row["fault_injections"])
    assert output["metrics"]["modes"]["fixed_pipeline"]["overall"]["fault_recovery"]["recovery_rate"] == 1.0
    assert output["comparison"]["modes"]["fixed_pipeline"]["recovery_rate"] == 1.0
    report = output["comparison_markdown_path"].read_text(encoding="utf-8")
    assert "## Fault Recovery" in report
    assert "does not imply a changed recovery strategy" in report


def test_zero_retry_baseline_measures_unrecovered_faults(tmp_path):
    source, image_root = _run_data(tmp_path)
    output = run_gqa_benchmark(
        Backend(),
        source,
        tmp_path / "run",
        image_root=image_root,
        config=GQARunConfig(
            modes=("fixed_pipeline",),
            max_model_calls=4,
            max_retries=0,
            fault_rate=1.0,
            bootstrap_samples=50,
        ),
    )
    row = json.loads(output["predictions_path"].read_text().strip())
    assert row["fault_recovery"]["fault_injection_count"] == 2
    assert row["fault_recovery"]["recovered_fault_count"] == 0
    assert row["fault_recovery"]["recovery_rate"] == 0.0
    assert row["model_calls"] == 3


def test_persistent_faults_are_not_marked_as_recovered(tmp_path):
    source, image_root = _run_data(tmp_path)
    output = run_gqa_benchmark(
        Backend(),
        source,
        tmp_path / "run",
        image_root=image_root,
        config=GQARunConfig(
            modes=("fixed_pipeline",),
            max_model_calls=3,
            max_retries=1,
            fault_rate=1.0,
            fault_first_attempt_only=False,
            bootstrap_samples=50,
        ),
    )
    row = json.loads(output["predictions_path"].read_text().strip())
    assert row["fault_recovery"]["fault_injection_count"] == 2
    assert row["fault_recovery"]["recovered_fault_count"] == 0
    assert row["retries"] == 1
    assert row["model_calls"] == 3


def test_direct_mode_never_injects_tool_faults(tmp_path):
    source, image_root = _run_data(tmp_path)
    output = run_gqa_benchmark(
        Backend(),
        source,
        tmp_path / "run",
        image_root=image_root,
        config=GQARunConfig(fault_rate=1.0, bootstrap_samples=50),
    )
    row = json.loads(output["predictions_path"].read_text().strip())
    assert row["correct"] is True
    assert row["fault_recovery"]["fault_injection_count"] == 0
    assert row["fault_recovery"]["recovery_rate"] is None


def test_retry_budget_validation_fails_fast():
    with pytest.raises(ValueError, match="max_retries"):
        GQARunConfig(
            modes=("agentic",), max_model_calls=3, max_retries=2
        ).validate()


def test_retry_and_corrective_share_faults_and_budget_but_diverge(tmp_path):
    source, image_root = _run_data(tmp_path)
    output = run_gqa_benchmark(
        Backend(),
        source,
        tmp_path / "run",
        image_root=image_root,
        config=GQARunConfig(
            modes=("fixed_pipeline",),
            recovery_strategies=("retry", "corrective"),
            max_model_calls=5,
            max_retries=1,
            fault_rate=1.0,
            fault_type="empty",
            fault_seed=9,
            fault_tools=("OD",),
            bootstrap_samples=50,
        ),
    )
    rows = [json.loads(line) for line in output["predictions_path"].read_text().splitlines()]
    retry, corrective = rows

    assert [row["question_id"] for row in rows] == ["q1", "q1"]
    assert [row["comparison_mode"] for row in rows] == [
        "fixed_pipeline:retry",
        "fixed_pipeline:corrective",
    ]
    assert all(row["mode"] == "fixed_pipeline" for row in rows)
    assert all(row["model_calls"] <= 5 for row in rows)
    assert all(row["fault_recovery"]["fault_injection_count"] == 1 for row in rows)
    assert all(row["fault_recovery"]["recovered_fault_count"] == 1 for row in rows)
    assert all(row["fault_injections"][0]["step_attempt"] == 1 for row in rows)

    retry_actions = retry["trajectory"][0]["action_history"]
    corrective_actions = corrective["trajectory"][0]["action_history"]
    assert retry_actions[0]["tool_call"] == corrective_actions[0]["tool_call"]
    assert retry_actions[0]["tool_call"] == retry_actions[1]["tool_call"]
    assert retry_actions[0]["backend_kwargs"] == retry_actions[1]["backend_kwargs"]
    assert corrective_actions[0]["tool_call"] != corrective_actions[1]["tool_call"]
    assert corrective_actions[1]["tool_call"]["task_name"] == "DENSE_REGION_CAPTION"
    assert corrective["fault_injections"][0]["task_name"] == "OD"

    comparison = output["comparison"]["comparisons"][0]
    assert comparison["baseline"] == "fixed_pipeline:retry"
    assert comparison["candidate"] == "fixed_pipeline:corrective"
    assert output["comparison"]["modes"][comparison["baseline"]]["recovery_rate"] == 1.0
    assert output["comparison"]["modes"][comparison["candidate"]]["recovery_rate"] == 1.0
    assert output["manifest"]["config"]["recovery_strategies"] == ["retry", "corrective"]
