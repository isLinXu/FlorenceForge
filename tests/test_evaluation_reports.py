"""Reporting regressions from raw task scores through persisted benchmark reports."""

import json

import pytest
import torch

from florence_forge.evaluation.benchmark import BenchmarkEvaluator
from florence_forge.evaluation.benchmark_parallel import benchmark_parallel_worker
from florence_forge.evaluation.benchmark_pdf_report import _task_pdf_rows
from florence_forge.evaluation.benchmark_reports import generate_benchmark_report
from florence_forge.evaluation.benchmark_statistics import (
    analyze_performance_trends,
    compute_overall_summary,
    compute_statistical_summary,
    compute_task_performance,
)
from florence_forge.evaluation.evaluator import MultiTaskEvaluator
from florence_forge.evaluation.evaluator_reporting import (
    compare_evaluation_reports,
    compute_overall_metrics,
)


def test_detection_micro_rates_use_box_counts_and_exclude_unrelated_tasks():
    def task(n, tp, fp, fn):
        return {
            "sample_count": n,
            "metrics": {
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "precision": tp / (tp + fp),
            },
        }

    tasks = {
        "OD": task(2, 2, 5, 0),
        "OD_VP": task(1, 10, 0, 1),
        "OCR": {"sample_count": 20, "metrics": {"character_accuracy": 1}},
    }
    scores = compute_overall_metrics(tasks)
    assert scores["total_true_positives"] == 12
    assert scores["total_false_positives"] == 5
    assert scores["total_false_negatives"] == 1
    assert scores["micro_precision"] == pytest.approx(12 / 17)
    assert scores["micro_recall"] == pytest.approx(12 / 13)
    assert scores["micro_f1"] == pytest.approx(24 / 30)
    assert scores["avg_precision"] == pytest.approx((2 * 2 / 7 + 1) / 3)
    assert "micro_f1" not in compute_overall_metrics({"OCR": tasks["OCR"]})


def test_evaluator_comparison_classifies_direction_and_preserves_unsigned_context(
    tmp_path,
):
    def report(ap, edit, ratio):
        metrics = {"mAP": ap, "edit_distance": edit, "length_ratio": ratio}
        tasks = {"OD": {"sample_count": 4, "metrics": metrics}}
        return {
            "overall_metrics": compute_overall_metrics(tasks),
            "task_metrics": tasks,
        }

    evaluator = MultiTaskEvaluator.__new__(MultiTaskEvaluator)
    evaluator.evaluation_results = report(0.25, 1, 1)
    evaluator.task_metrics = evaluator.evaluation_results["task_metrics"]
    target = tmp_path / "comparison.json"
    comparison = evaluator.compare_with_baseline(report(0.75, 2, 0), output_file=target)
    assert json.loads(target.read_text()) == comparison
    assert set(comparison["improvements"]) == {"avg_edit_distance"}
    assert set(comparison["regressions"]) == {"avg_mAP"}
    assert comparison["overall_changes"]["avg_length_ratio"]["relative"] is None
    assert comparison["overall_changes"]["avg_length_ratio"]["status"] == "unclassified"
    assert comparison["overall_changes"]["num_tasks"]["status"] == "unchanged"
    assert comparison["task_comparisons"]["OD"]["mAP"]["absolute"] == -0.5
    assert evaluator.get_task_performance_summary()["OD"]["key_metrics"]["mAP"] == 0.25


def test_metrics_on_different_task_support_are_not_compared():
    def report(secondary):
        tasks = {
            "A": {"sample_count": 1, "metrics": {"bleu": 1.0}},
            "B": {"sample_count": 2, "metrics": secondary},
        }
        return {
            "task_metrics": tasks,
            "overall_metrics": compute_overall_metrics(tasks),
        }

    comparison = compare_evaluation_reports(report({}), report({"bleu": 0}))
    assert "avg_bleu" not in comparison["overall_changes"]
    assert comparison["incomparable_metric_support"]["avg_bleu"] == {
        "current": {"A": 1},
        "baseline": {"A": 1, "B": 2},
    }
    assert comparison["task_comparisons"]["A"]["bleu"]["status"] == "unchanged"


def test_rankings_and_renderers_share_only_measured_quality_scores(tmp_path):
    performance = {
        "OD": {
            "total_samples": 3,
            "average_metrics": {
                "mAP": {"mean": 0.25},
                "false_positives": {"mean": 100},
            },
        },
        "other": {"total_samples": 2, "average_metrics": {"length_ratio": 0.8}},
    }
    results = {
        "benchmark_info": {},
        "task_performance": performance,
        "overall_summary": {
            "total_datasets": 1,
            "total_samples": 5,
            "average_metrics": {"avg_mAP": 0.25},
        },
    }
    stats = compute_statistical_summary(results)
    assert stats["average_performance_score"] == 0.25
    assert stats["total_metrics_computed"] == 3
    assert (
        compute_statistical_summary({"task_performance": {"x": performance["other"]}})[
            "average_performance_score"
        ]
        is None
    )
    assert analyze_performance_trends(results)["task_difficulty_ranking"] == [
        ("OD", 0.25)
    ]
    assert _task_pdf_rows(performance)[1:] == [
        ["OD", "3", "—", "—", "0.2500"],
        ["other", "2", "—", "—", "—"],
    ]
    results["statistical_summary"] = stats
    for fmt in ("markdown", "html", "json"):
        generate_benchmark_report(results, tmp_path / fmt, format=fmt)
    md = (tmp_path / "markdown").read_text()
    assert "平均 mAP: 0.2500" in md and "平均准确率" not in md and "样本数: 3" in md
    html = (tmp_path / "html").read_text()
    assert "50.1250" not in html and "平均 mAP" in html and "<td>0.2500</td>" in html
    assert (
        json.loads((tmp_path / "json").read_text())["metadata"][
            "total_datasets_evaluated"
        ]
        == 1
    )


def test_archived_benchmark_summaries_read_measured_counts_and_raw_worker_metrics():
    results = {
        "old_serial": {
            "dataset_info": {"total_samples": 100},
            "overall_metrics": {"total_samples": 3, "avg_edit_distance": 1},
            "metrics": {},
        },
        "old_worker": {
            "evaluation_info": {"total_samples": 2, "evaluation_time": 0.1},
            "overall_metrics": {"avg_edit_distance": 7},
            "task_metrics": {
                "OCR": {"sample_count": 2, "metrics": {"edit_distance": 7}}
            },
        },
    }
    summary = compute_overall_summary(results)
    assert summary["total_samples"] == 5
    assert summary["best_performance"]["avg_edit_distance"]["dataset"] == "old_serial"
    assert "total_samples" not in summary["best_performance"]
    assert compute_task_performance(results)["OCR"]["total_samples"] == 2


def test_benchmark_worker_and_serial_emit_same_scores_for_capped_dataset(
    tmp_path, monkeypatch
):
    from florence_forge.data.collate import Florence2Collator

    class Dataset:
        task_indices = {"OD": [0, 2], "REGION_TO_CATEGORY": [1]}
        collate_fn = Florence2Collator()

        def __len__(self):
            return 3

        def get_task_statistics(self):
            return {
                "total_samples": 3,
                "task_counts": {"OD": 2, "REGION_TO_CATEGORY": 1},
            }

        def __getitem__(self, index):
            assert index < 2
            return {
                "input_ids": torch.tensor([1]),
                "pixel_values": torch.ones(1),
                "answer": "cat<loc_0><loc_0><loc_100><loc_100>",
                "task_type": ["OD", "REGION_TO_CATEGORY"][index],
            }

    class Model(torch.nn.Module):
        def generate(self, input_ids, **kwargs):
            return input_ids + 1

        def decode(self, ids, **kwargs):
            return ["cat<loc_0><loc_0><loc_100><loc_100>"] * len(ids)

    model, dataset = Model(), Dataset()
    config = {
        "batch_size": 1,
        "num_workers": 0,
        "enable_monitoring": False,
        "enable_incremental": False,
        "cache_dir": str(tmp_path / "cache"),
        "max_samples_per_task": 1,
    }
    benchmark = BenchmarkEvaluator(model=model, device="cpu", config=config)
    assert benchmark.evaluator.device.type == "cpu"
    serial = benchmark.run_benchmark({"heldout": dataset}, tmp_path / "serial")
    saved = json.loads((tmp_path / "serial" / "benchmark_results.json").read_text())
    assert saved["benchmark_info"] == serial["benchmark_info"]
    assert saved["overall_summary"]["total_samples"] == 2

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    benchmark_parallel_worker(
        0,
        {
            "model_template": model,
            "assignments": [[("heldout", dataset)]],
            "gpu_ids": [0],
            "config": config,
            "enable_incremental": False,
            "cache_dir": config["cache_dir"],
            "output_path": str(tmp_path / "parallel"),
            "result_dir": str(tmp_path / "worker"),
        },
    )
    worker = torch.load(
        tmp_path / "worker/worker_0.pt", map_location="cpu", weights_only=True
    )
    serial_data = serial["dataset_results"]["heldout"]
    assert worker["heldout"]["dataset_info"] == serial_data["dataset_info"]
    assert worker["heldout"]["metrics"] == serial_data["metrics"]
    assert compute_task_performance(worker)["OD"]["average_metrics"]["mAP"]["mean"] == 1
    assert compute_overall_summary(worker)["total_samples"] == 2
    assert worker["heldout"]["dataset_info"]["available_samples"] == 3
