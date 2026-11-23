"""Evaluator reporting helpers — bad-case export, result normalization, persistence."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .metric_comparison import compare_metrics, finite_number

logger = logging.getLogger(__name__)

_DETECTION_COUNTS = ("true_positives", "false_positives", "false_negatives")


def iter_result_items(
    results: Union[List[Dict[str, Any]], Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Normalize evaluation results to a per-sample dict list."""
    if isinstance(results, list):
        return [item for item in results if isinstance(item, dict)]

    if not isinstance(results, dict):
        return []

    predictions = results.get("predictions")
    references = results.get("references")
    if isinstance(predictions, list) and isinstance(references, list):
        task_type = results.get("task_type")
        return [
            {
                "sample_id": idx,
                "task_type": task_type,
                "prediction": pred,
                "reference": ref,
            }
            for idx, (pred, ref) in enumerate(zip(predictions, references))
        ]

    items = results.get("items") or results.get("samples") or results.get("bad_cases")
    if isinstance(items, list):
        return [item for item in items if isinstance(item, dict)]
    return []


def infer_case_score(item: Dict[str, Any]) -> Optional[float]:
    """Infer a scalar score for bad-case filtering."""
    for key in ("score", "metric", "accuracy", "f1", "exact_match"):
        value = item.get(key)
        if isinstance(value, (int, float, bool)):
            return float(value)

    metrics = item.get("metrics")
    if isinstance(metrics, dict):
        for key in ("score", "accuracy", "f1", "exact_match", "bleu", "rouge1_f1"):
            value = metrics.get(key)
            if isinstance(value, (int, float, bool)):
                return float(value)

    prediction = item.get("prediction")
    reference = item.get("reference")
    if prediction is not None and reference is not None:
        return float(str(prediction).strip() == str(reference).strip())
    return None


def export_bad_cases_to_jsonl(
    results: Union[List[Dict[str, Any]], Dict[str, Any]],
    *,
    threshold: float = 0.5,
    output_dir: Union[str, Path] = "bad_cases",
    filename: str = "bad_cases.jsonl",
) -> Path:
    """Export low-scoring samples as JSONL for relabeling."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    bad_case_path = output_path / filename

    bad_cases = []
    for sample_id, item in enumerate(iter_result_items(results)):
        score = infer_case_score(item)
        is_bad = bool(item.get("is_bad", False)) or (
            score is not None and score <= threshold
        )
        if not is_bad:
            continue
        bad_cases.append({
            "sample_id": item.get("sample_id", sample_id),
            "task_type": item.get("task_type"),
            "prediction": item.get("prediction"),
            "reference": item.get("reference"),
            "score": score,
            "threshold": threshold,
            "metadata": item.get("metadata", {}),
        })

    with open(bad_case_path, "w", encoding="utf-8") as f:
        for item in bad_cases:
            f.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")

    logger.info("已导出 %d 个 bad case 到: %s", len(bad_cases), bad_case_path)
    return bad_case_path


def save_evaluation_results(
    results: Dict[str, Any],
    predictions: Dict[str, List[Dict]],
    output_dir: Union[str, Path],
) -> None:
    """Persist evaluation metrics and per-task predictions."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)

    for task_type, task_predictions in predictions.items():
        task_file = output_dir / f"predictions_{task_type}.json"
        with open(task_file, "w", encoding="utf-8") as f:
            json.dump(task_predictions, f, indent=2, ensure_ascii=False)

    logger.info("评估结果已保存到: %s", output_dir)


def compute_overall_metrics(task_metrics: Dict[str, Dict]) -> Dict[str, float]:
    """Weight task scores by sample count and pool detection decisions separately."""
    weighted = defaultdict(float)
    support = defaultdict(int)
    counts = defaultdict(int)
    for data in task_metrics.values():
        n = data["sample_count"]
        metrics = data["metrics"]
        if n <= 0:
            continue
        for name, value in metrics.items():
            if finite_number(value):
                weighted[name] += float(value) * n
                support[name] += n
        if all(finite_number(metrics.get(key)) for key in _DETECTION_COUNTS):
            for key in _DETECTION_COUNTS:
                counts[key] += int(metrics[key])

    overall = {f"avg_{name}": value / support[name] for name, value in weighted.items()}
    if counts:
        tp, fp, fn = (counts[key] for key in _DETECTION_COUNTS)
        overall.update({f"total_{name}": value for name, value in counts.items()})
        overall.update(
            micro_precision=tp / (tp + fp) if tp + fp else 0.0,
            micro_recall=tp / (tp + fn) if tp + fn else 0.0,
            micro_f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        )
    overall["num_tasks"] = len(task_metrics)
    overall["total_samples"] = sum(
        data["sample_count"] for data in task_metrics.values()
    )
    return overall


def _metric_support(name, tasks):
    """Return the task/sample counts contributing to one standard overall metric."""
    if name.startswith("avg_"):
        required = (name[4:],)
    elif name in {
        "micro_precision",
        "micro_recall",
        "micro_f1",
        *(f"total_{key}" for key in _DETECTION_COUNTS),
    }:
        required = _DETECTION_COUNTS
    else:
        return None
    return {
        task: data["sample_count"]
        for task, data in tasks.items()
        if data.get("sample_count", 0) > 0
        and all(finite_number(data["metrics"].get(key)) for key in required)
    }


def compare_evaluation_reports(current, baseline):
    """Compare overall and per-task metrics on matching known support."""
    current_info = current.get("evaluation_info", {})
    baseline_info = baseline.get("evaluation_info", {})
    if (
        current_info.get("cohort_sha256")
        and baseline_info.get("cohort_sha256")
        and current_info["cohort_sha256"] != baseline_info["cohort_sha256"]
    ):
        raise ValueError("两次评估的样本或图片内容不同，无法对比")

    changes = compare_metrics(
        current.get("overall_metrics", {}), baseline.get("overall_metrics", {})
    )
    current_tasks = current.get("task_metrics", {})
    baseline_tasks = baseline.get("task_metrics", {})
    excluded = {}
    if "task_metrics" in current and "task_metrics" in baseline:
        for name in list(changes):
            new = _metric_support(name, current_tasks)
            old = _metric_support(name, baseline_tasks)
            if new != old:
                excluded[name] = {"current": new, "baseline": old}
                del changes[name]
    task_changes = {}
    for task, data in current_tasks.items():
        previous = baseline_tasks.get(task)
        if previous is not None and data.get("sample_count") == previous.get(
            "sample_count"
        ):
            task_changes[task] = compare_metrics(data["metrics"], previous["metrics"])
    return {
        "overall_changes": changes,
        "task_comparisons": task_changes,
        "incomparable_metric_support": excluded,
    }
