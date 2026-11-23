"""评估器单元测试。"""

import json

import pytest
import torch

from florence_forge.evaluation.evaluator import MultiTaskEvaluator


class DummyModel:
    def __init__(self):
        self.processor = object()

    def generate(self, *args, **kwargs):
        return None

    def to(self, device):
        return self


class DecodeOnlyModel:
    def __init__(self):
        self.decoded = None

    def generate(self, *args, **kwargs):
        return torch.tensor([[1, 2]])

    def decode(self, token_ids, skip_special_tokens=True):
        self.decoded = (token_ids, skip_special_tokens)
        return ["decoded text"]

    def to(self, device):
        return self


class ProcessorBackedDataset:
    processor = object()
    backend = None
    collate_fn = object()


def test_clean_prediction_removes_florence_prompt():
    evaluator = MultiTaskEvaluator(DummyModel(), device="cpu")
    cleaned = evaluator._clean_prediction("<CAPTION> a cat on a sofa", "CAPTION")
    assert cleaned == "a cat on a sofa"


def test_clean_reference_removes_florence_prompt():
    evaluator = MultiTaskEvaluator(DummyModel(), device="cpu")
    cleaned = evaluator._clean_reference("<OCR> hello world", "OCR")
    assert cleaned == "hello world"


def test_extract_generated_tokens_removes_only_matching_prompt_prefix():
    evaluator = MultiTaskEvaluator(DummyModel(), device="cpu")
    input_ids = torch.tensor([[1, 2, 3]])

    full_sequence = torch.tensor([[1, 2, 3, 4, 5]])
    new_only = torch.tensor([[4, 5]])
    longer_without_prompt = torch.tensor([[9, 9, 9, 4, 5]])

    assert evaluator._extract_generated_tokens(full_sequence, input_ids).tolist() == [[4, 5]]
    assert evaluator._extract_generated_tokens(new_only, input_ids).tolist() == [[4, 5]]
    assert evaluator._extract_generated_tokens(longer_without_prompt, input_ids).tolist() == [[9, 9, 9, 4, 5]]


def test_evaluator_accepts_model_decode_without_processor():
    model = DecodeOnlyModel()
    evaluator = MultiTaskEvaluator(model, device="cpu")

    tokens = torch.tensor([[1, 2, 3]])
    decoded = evaluator._decode_token_ids(tokens)

    assert decoded == ["decoded text"]
    assert model.decoded == (tokens, True)


def test_evaluator_disables_workers_for_processor_backed_dataset():
    evaluator = MultiTaskEvaluator(DummyModel(), device="cpu")

    num_workers = evaluator._resolve_num_workers(ProcessorBackedDataset(), 4)

    assert num_workers == 0


def test_export_bad_cases_writes_thresholded_jsonl(tmp_path):
    evaluator = MultiTaskEvaluator(DummyModel(), device="cpu")
    results = [
        {"sample_id": "a", "task_type": "CAPTION", "prediction": "cat", "reference": "dog", "score": 0.2},
        {"sample_id": "b", "task_type": "CAPTION", "prediction": "cat", "reference": "cat", "score": 0.9},
        {"sample_id": "c", "task_type": "OCR", "prediction": "helo", "reference": "hello"},
    ]

    output_file = evaluator.export_bad_cases(results, threshold=0.5, output_dir=tmp_path)

    exported = [
        json.loads(line)
        for line in output_file.read_text(encoding="utf-8").splitlines()
    ]

    assert [item["sample_id"] for item in exported] == ["a", "c"]
    assert exported[0]["score"] == 0.2
    assert exported[1]["score"] == 0.0


def test_export_bad_cases_accepts_evaluate_task_result_dict(tmp_path):
    evaluator = MultiTaskEvaluator(DummyModel(), device="cpu")
    result = {
        "task_type": "CAPTION",
        "predictions": ["a cat", "a dog"],
        "references": ["a cat", "a bird"],
    }

    output_file = evaluator.export_bad_cases(result, threshold=0.5, output_dir=tmp_path)

    exported = [
        json.loads(line)
        for line in output_file.read_text(encoding="utf-8").splitlines()
    ]

    assert len(exported) == 1
    assert exported[0]["prediction"] == "a dog"
    assert exported[0]["task_type"] == "CAPTION"


def test_task_limit_is_applied_before_reading_or_generating():
    from florence_forge.data.collate import Florence2Collator

    class Dataset:
        processor = backend = None
        task_indices = {"OCR": [0, 2], "CAPTION": [1, 3]}
        collate_fn = Florence2Collator()
        seen = []

        def __len__(self):
            return 4

        def __getitem__(self, idx):
            self.seen.append(idx)
            assert idx < 2
            return {"input_ids": torch.tensor([idx]), "pixel_values": torch.ones(1),
                    "answer": "ok", "task_type": ["OCR", "CAPTION"][idx]}

    class Model(torch.nn.Module):
        def generate(self, input_ids, **kwargs):
            return input_ids

        def decode(self, ids, **kwargs):
            return ["ok"] * len(ids)

    dataset = Dataset()
    evaluator = MultiTaskEvaluator(Model(), device="cpu")
    report = evaluator.evaluate_dataset(dataset, max_samples_per_task=1, num_workers=0)
    assert dataset.seen == [0, 1]
    assert report["evaluation_info"]["task_sample_counts"] == {"OCR": 1, "CAPTION": 1}


def test_mixed_decoding_preserves_locations_and_raw_empty_reference():
    from types import SimpleNamespace

    class Model(DecodeOnlyModel):
        processor = SimpleNamespace(tokenizer=SimpleNamespace(
            bos_token="<s>", eos_token="</s>", pad_token="<pad>"))

        def generate(self, input_ids, **kwargs):
            return input_ids

        def decode(self, token_ids, skip_special_tokens=True):
            return [str(row.item()) if skip_special_tokens else f"</s><s><loc_{row.item()}></s><pad>"
                    for row in token_ids]

    evaluator = MultiTaskEvaluator(Model(), device="cpu")
    rows = evaluator._evaluate_batch({
        "input_ids": torch.tensor([[1], [2], [3]]), "pixel_values": torch.ones(3, 1),
        "task_types": ["OCR_WITH_REGION", "OCR", "OPEN_VOCABULARY_DETECTION"],
        "answer": ["", None, "raw"], "labels": torch.tensor([[4], [5], [6]]),
    })
    assert rows == [("<loc_1>", "", "OCR_WITH_REGION"), ("2", "5", "OCR"),
                    ("<loc_3>", "raw", "OPEN_VOCABULARY_DETECTION")]


@pytest.mark.parametrize("device", ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
def test_paired_eval_cli(tmp_path, monkeypatch, device):
    from PIL import Image
    from florence_forge.cli.main import create_parser
    from florence_forge.cli.commands_eval import run_eval_task
    from florence_forge.core import model

    image = tmp_path / "sample.png"
    Image.new("RGB", (2, 2), color="red").save(image)
    manifest = tmp_path / "holdout.jsonl"
    manifest.write_text(
        json.dumps({"image": image.name, "prefix": "<OCR>", "suffix": "yes"}) + "\n" +
        json.dumps({"image": "excluded.png", "prefix": "<OCR>", "suffix": "yes"}) + "\n")

    class FlorenceProcessor:
        tokenizer = None
        eos_token_id = 2
        pad_token_id = 0
        def __init__(self):
            self.tokenizer = self

        def __call__(self, text, images=None, **kwargs):
            if images is None:
                # Both tokenizers lose the original reference.
                return {"input_ids": torch.tensor([[9]])}
            return {"input_ids": torch.tensor([[1]]), "pixel_values": torch.tensor([[1.]])}

    class FixtureModel(torch.nn.Module):
        change_image = False

        def __init__(self, config):
            super().__init__()
            self.processor = FlorenceProcessor()
            self.candidate = config.model_name == "candidate"
            self.register_buffer("offset", torch.tensor(int(self.candidate)))

        def load(self):
            if self.candidate and self.change_image:
                Image.new("RGB", (2, 2), color="blue").save(image)

        def generate(self, input_ids, pixel_values, **kwargs):
            assert input_ids.device == self.offset.device
            return (input_ids + self.offset) * pixel_values.long()

        def decode(self, token_ids, **kwargs):
            return ["yes" if int(row.item()) == 2 else "no" for row in token_ids]

    monkeypatch.setattr(model, "Florence2MultiTaskModel", FixtureModel)
    path = tmp_path / "report.json"
    args = create_parser().parse_args([
        "eval", "--model", "candidate", "--baseline-model", "baseline", "--device", device,
        "--data", str(manifest), "--output", str(path), "--max-samples-per-task", "1"])
    assert run_eval_task(args)
    result = json.loads(path.read_text())
    summary = result["comparison"]
    assert summary["task_sample_counts"] == {"OCR": 1}
    assert summary["delta_finetuned_minus_base"]["avg_character_accuracy"] == 1
    changes = summary["task_comparisons"]["OCR"]
    assert changes["character_accuracy"]["relative"] is None
    assert changes["character_accuracy"]["status"] == changes["edit_distance"]["status"] == "improved"
    assert changes["edit_distance"]["absolute"] < 0
    assert len(summary["cohort_sha256"]) == 64

    FixtureModel.change_image = True
    args.output = str(tmp_path / "changed.json")
    assert not run_eval_task(args)
    assert not (tmp_path / "changed.json").exists()

    from florence_forge.data.image_cache import _load_image_cached
    assert _load_image_cached(str(image)).getpixel((0, 0)) == (0, 0, 255)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
def test_batch_throughput_counts_measured_examples(device):
    from florence_forge.evaluation.advanced_metrics.efficiency_metrics_calculator import EfficiencyMetricsCalculator

    benchmark = EfficiencyMetricsCalculator(device=device, warmup_runs=1)
    benchmark.set_model(torch.nn.Linear(8, 4).to(device))
    samples = [torch.ones(8, device=device) for _ in range(4)]
    measured = benchmark.benchmark_throughput(samples, batch_sizes=[1, 4], num_iterations=3)
    assert set(measured["batch_size_results"]) == {1, 4}
    for size, run in measured["batch_size_results"].items():
        assert run["total_samples"] == size * 3
        assert run["total_inferences"] == 3
        assert run["throughput_samples_per_sec"] == pytest.approx(size * 3 / run["actual_duration"])
    assert measured["optimal_batch_size"] in (1, 4)
    assert measured["max_throughput"] > 0
