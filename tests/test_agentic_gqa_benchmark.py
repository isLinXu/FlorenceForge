"""End-to-end offline tests for the unified GQA experiment runner."""

import hashlib
import json

import pytest
from PIL import Image

from florence_forge.evaluation.agentic_gqa_benchmark import (
    GQARunConfig,
    run_gqa_benchmark,
)


class FakeBackend:
    def __init__(self):
        self.calls = []

    def supports_task(self, task_name):
        return True

    def predict_task(self, images, task_name, text_input=None, **kwargs):
        self.calls.append({"task_name": task_name, "text_input": text_input, "kwargs": kwargs})
        if task_name == "VQA":
            if text_input.startswith("Explode"):
                raise RuntimeError("injected VQA failure")
            if text_input.startswith("Empty"):
                return ""
            return "The red dogs" if text_input.startswith("Color") else "wrong"
        if task_name == "OD":
            return "<|box|>(10,20),(30,40)<end_of_box>"
        if task_name == "COUNT_VP":
            return "2"
        return "two red dogs"


def _dataset(tmp_path, records):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    for image_id in {record["imageId"] for record in records}:
        Image.new("RGB", (12, 10), color="red").save(image_dir / f"{image_id}.jpg")
    source = tmp_path / "questions.json"
    source.write_text(json.dumps(records), encoding="utf-8")
    return source, image_dir


def _records():
    return [
        {
            "questionId": "q1",
            "imageId": "one",
            "question": "Color of the dogs?",
            "fullAnswer": "red dogs",
            "operations": [{}, {}],
        },
        {
            "questionId": "q2",
            "imageId": "two",
            "question": "How many dogs?",
            "fullAnswer": "2",
            "semantic": [{}],
        },
    ]


def test_direct_writes_predictions_metrics_and_reproducible_manifest(tmp_path):
    source, image_root = _dataset(tmp_path, _records())
    backend = FakeBackend()

    output = run_gqa_benchmark(
        backend,
        source,
        tmp_path / "run",
        image_root=image_root,
        config=GQARunConfig(modes=("direct",), seed=7),
    )

    rows = [json.loads(line) for line in output["predictions_path"].read_text().splitlines()]
    assert [row["correct"] for row in rows] == [True, False]
    assert rows[0]["normalized_prediction"] == "red dogs"
    assert rows[0]["model_calls"] == 1
    assert output["metrics"]["modes"]["direct"]["overall"]["exact_match"] == 0.5

    manifest = json.loads(output["manifest_path"].read_text())
    assert manifest["config"]["seed"] == 7
    assert manifest["data"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert manifest["data"]["sample_ids_sha256"]
    assert manifest["code"]["commit"]
    assert manifest["environment"]["packages"]["torch"]


def test_fixed_and_agentic_share_budget_and_feed_state_to_vqa(tmp_path):
    source, image_root = _dataset(tmp_path, _records())
    backend = FakeBackend()
    orchestrator_configs = []

    def factory(backend_arg, config):
        orchestrator_configs.append(config)
        from florence_forge.agentic.agentic_orchestrator import AgenticOrchestrator

        return AgenticOrchestrator(backend_arg, config)

    output = run_gqa_benchmark(
        backend,
        source,
        tmp_path / "run",
        image_root=image_root,
        config=GQARunConfig(
            modes=("fixed_pipeline", "agentic"),
            max_model_calls=4,
            bootstrap_samples=100,
            bootstrap_seed=19,
        ),
        orchestrator_factory=factory,
    )

    rows = [json.loads(line) for line in output["predictions_path"].read_text().splitlines()]
    assert len(rows) == 4
    assert all(row["model_calls"] <= 4 for row in rows)
    assert all(row["result"]["steps"] for row in rows)
    assert all(config.max_steps == 3 and config.max_retries == 0 for config in orchestrator_configs)
    vqa_calls = [call for call in backend.calls if call["task_name"] == "VQA"]
    assert len(vqa_calls) == 4
    assert all("Visual observations:" in call["text_input"] for call in vqa_calls)
    assert all(call["text_input"].startswith("Answer with one short phrase") for call in vqa_calls)
    assert any("two red dogs" in call["text_input"] for call in vqa_calls)
    assert all("descriptions" not in call["text_input"] for call in vqa_calls)
    assert all("pending issues" not in call["text_input"] for call in vqa_calls)
    assert set(output["metrics"]["modes"]) == {"fixed_pipeline", "agentic"}
    assert output["comparison"]["bootstrap_samples"] == 100
    assert output["comparison"]["seed"] == 19
    assert output["comparison"]["comparisons"][0]["baseline"] == "fixed_pipeline"
    assert output["comparison_json_path"].is_file()
    assert "Pairwise Deltas" in output["comparison_markdown_path"].read_text()
    manifest = json.loads(output["manifest_path"].read_text())
    assert manifest["artifacts"]["comparison_json"] == "comparison.json"
    assert manifest["config"]["bootstrap_seed"] == 19


def test_sample_exception_and_empty_prediction_are_distinguished(tmp_path):
    records = _records() + [
        {"questionId": "q3", "imageId": "three", "question": "Explode now?", "answer": "x"},
        {"questionId": "q4", "imageId": "four", "question": "Empty now?", "answer": "x"},
    ]
    source, image_root = _dataset(tmp_path, records)

    output = run_gqa_benchmark(
        FakeBackend(), source, tmp_path / "run", image_root=image_root
    )
    rows = [json.loads(line) for line in output["predictions_path"].read_text().splitlines()]

    assert len(rows) == 4
    assert "injected VQA failure" in rows[2]["error"]
    assert rows[2]["correct"] is False
    assert rows[3]["error"] is None
    assert rows[3]["prediction"] == ""
    assert rows[3]["correct"] is False
    overall = output["metrics"]["modes"]["direct"]["overall"]
    assert overall["execution_error_count"] == 1
    assert overall["empty_prediction_count"] == 1
    assert overall["sample_count"] == 4


def test_missing_image_is_recorded_and_following_sample_runs(tmp_path):
    source, image_root = _dataset(tmp_path, _records())
    (image_root / "one.jpg").unlink()

    output = run_gqa_benchmark(FakeBackend(), source, tmp_path / "run", image_root=image_root)
    rows = [json.loads(line) for line in output["predictions_path"].read_text().splitlines()]

    assert "FileNotFoundError" in rows[0]["error"]
    assert rows[1]["error"] is None


def test_unimplemented_ablation_fails_before_creating_output(tmp_path):
    source, image_root = _dataset(tmp_path, _records())
    output_dir = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="not implemented"):
        run_gqa_benchmark(
            FakeBackend(),
            source,
            output_dir,
            image_root=image_root,
            config=GQARunConfig(modes=("agentic_no_state",)),
        )
    assert not output_dir.exists()


def test_vqa_capability_failure_is_fail_fast(tmp_path):
    source, image_root = _dataset(tmp_path, _records())

    class NoVQA(FakeBackend):
        def supports_task(self, task_name):
            return task_name != "VQA"

    with pytest.raises(ValueError, match="does not support VQA"):
        run_gqa_benchmark(NoVQA(), source, tmp_path / "run", image_root=image_root)


def test_generation_config_is_passed_to_vqa(tmp_path):
    source, image_root = _dataset(tmp_path, _records())
    backend = FakeBackend()
    run_gqa_benchmark(
        backend,
        source,
        tmp_path / "run",
        image_root=image_root,
        config=GQARunConfig(max_new_tokens=19, num_beams=2),
    )
    assert all(
        call["kwargs"] == {"max_new_tokens": 19, "num_beams": 2}
        for call in backend.calls
    )


def test_model_adapter_uses_backend_prompt_for_vqa_and_native_tools():
    from florence_forge.evaluation.agentic_gqa_benchmark import ModelTaskAdapter

    class Backend:
        def supports_task(self, task_name):
            return task_name in {"VQA", "OD"}

        def get_task_prompt(self, task_name):
            return {"VQA": "Answer:", "OD": "Detect objects"}[task_name]

    class Model:
        _backend = Backend()

        def __init__(self):
            self.calls = []

        def generate(self, **kwargs):
            self.calls.append(kwargs)
            return "answer"

    model = Model()
    adapter = ModelTaskAdapter(model)
    assert adapter.predict_task("image", "VQA", "question") == "answer"
    assert adapter.predict_task("image", "OD") == "answer"
    assert [call["task_prompt"] for call in model.calls] == ["Answer:", "Detect objects"]


def test_paligemma_adapter_declares_detection_query_requirement():
    from florence_forge.evaluation.agentic_gqa_benchmark import ModelTaskAdapter

    class Backend:
        BACKEND_NAME = "paligemma"

    assert ModelTaskAdapter(type("Model", (), {"_backend": Backend()})()).requires_detection_query


@pytest.mark.parametrize(
    ("requires_query", "expected_query"),
    [(True, "bushes"), (False, None)],
)
def test_detection_query_is_backend_aware_and_not_oracle_derived(
    tmp_path, requires_query, expected_query
):
    class QueryBackend(FakeBackend):
        requires_detection_query = requires_query

    records = [{
        "questionId": "query",
        "imageId": "query-image",
        "question": "What is in front of the bushes?",
        "answer": "train tracks",
        # Deliberately conflicting annotation: the runner must use question text.
        "semantic": [{"operation": "select", "argument": "not-the-query"}],
    }]
    source, image_root = _dataset(tmp_path, records)
    backend = QueryBackend()
    run_gqa_benchmark(
        backend,
        source,
        tmp_path / "run",
        image_root=image_root,
        config=GQARunConfig(modes=("fixed_pipeline",)),
    )

    od_calls = [call for call in backend.calls if call["task_name"] == "OD"]
    assert [call["text_input"] for call in od_calls] == [expected_query]


def test_detection_query_does_not_swallow_later_clauses():
    from florence_forge.evaluation.agentic_gqa_benchmark import extract_gqa_detection_query

    assert extract_gqa_detection_query("Which side of the picture is the spectator on?") == "spectator"
    assert extract_gqa_detection_query("Who is wearing the jeans?") == "person"
    assert extract_gqa_detection_query("How many dogs are there?") == "dogs"
    assert extract_gqa_detection_query("What is the street sign on?") == "street sign"


def test_direct_prompt_remains_unchanged_without_context():
    from florence_forge.evaluation.agentic_gqa_benchmark import default_gqa_vqa_predict

    class Backend:
        def predict_task(self, **kwargs):
            self.text_input = kwargs["text_input"]
            return "train"

    backend = Backend()
    assert default_gqa_vqa_predict(backend, "image", "What is this?", None) == "train"
    assert backend.text_input == "What is this?"
