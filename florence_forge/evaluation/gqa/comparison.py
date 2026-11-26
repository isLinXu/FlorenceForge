"""Paired bootstrap confidence intervals and reports for GQA experiment runs."""

from __future__ import annotations

import json
import math
import random
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence


def load_gqa_prediction_records(
    predictions: str | Path | Iterable[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Load prediction rows from JSONL or an existing in-memory iterable."""
    if isinstance(predictions, (str, Path)):
        path = Path(predictions)
        records = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"Prediction line {line_number} must be an object")
                records.append(row)
        return records
    return [dict(row) for row in predictions]


def _percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    rank = min(len(ordered), max(1, math.ceil(probability * len(ordered))))
    return ordered[rank - 1]


def _interval(
    values: Sequence[float],
    confidence_level: float,
) -> Dict[str, float]:
    tail = (1.0 - confidence_level) / 2.0
    return {
        "lower": _percentile(values, tail),
        "upper": _percentile(values, 1.0 - tail),
    }


def _group_and_validate(
    records: Sequence[Mapping[str, Any]],
) -> tuple[List[str], Dict[str, Dict[str, Mapping[str, Any]]], List[str]]:
    if not records:
        raise ValueError("Cannot compare an empty GQA prediction set")
    modes: List[str] = []
    grouped: Dict[str, Dict[str, Mapping[str, Any]]] = {}
    for row in records:
        # Recovery variants share a base mode but must remain separate paired arms.
        mode = str(row.get("comparison_mode") or row.get("mode") or "")
        question_id = str(row.get("question_id") or "")
        if not mode or not question_id:
            raise ValueError(
                "Every prediction row requires non-empty comparison_mode "
                "(or legacy mode) and question_id"
            )
        if mode not in grouped:
            modes.append(mode)
            grouped[mode] = {}
        if question_id in grouped[mode]:
            raise ValueError(f"Duplicate question ID {question_id!r} for mode {mode!r}")
        grouped[mode][question_id] = row

    sample_ids = sorted(grouped[modes[0]])
    expected = set(sample_ids)
    for mode in modes[1:]:
        actual = set(grouped[mode])
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(
                f"Paired comparison requires identical question IDs; mode {mode!r} "
                f"has missing={missing[:5]}, extra={extra[:5]}"
            )
    if not sample_ids:
        raise ValueError("GQA prediction modes contain no samples")

    for question_id in sample_ids:
        gold_values = {
            str(grouped[mode][question_id].get("normalized_gold", ""))
            for mode in modes
        }
        if len(gold_values) != 1:
            raise ValueError(
                f"Question {question_id!r} has inconsistent normalized gold answers across modes"
            )
    return modes, grouped, sample_ids


def compare_gqa_predictions(
    predictions: str | Path | Iterable[Mapping[str, Any]],
    *,
    bootstrap_samples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> Dict[str, Any]:
    """Compute paired percentile-bootstrap CIs for EM and pairwise EM deltas.

    The same resampled question indices are used for every mode in each
    replicate. Execution errors therefore remain incorrect observations rather
    than being removed from the paired sample.
    """
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1")

    records = load_gqa_prediction_records(predictions)
    modes, grouped, sample_ids = _group_and_validate(records)
    n = len(sample_ids)
    correct = {
        mode: [1 if grouped[mode][qid].get("correct") else 0 for qid in sample_ids]
        for mode in modes
    }
    calls = {
        mode: [float(grouped[mode][qid].get("model_calls") or 0) for qid in sample_ids]
        for mode in modes
    }
    latency = {
        mode: [
            float(grouped[mode][qid].get("latency_seconds") or 0.0)
            for qid in sample_ids
        ]
        for mode in modes
    }
    observed_em = {mode: sum(values) / n for mode, values in correct.items()}
    bootstrap_em: Dict[str, List[float]] = {mode: [] for mode in modes}
    pairs = list(combinations(modes, 2))
    bootstrap_delta = {pair: [] for pair in pairs}
    rng = random.Random(seed)

    for _ in range(bootstrap_samples):
        indices = [rng.randrange(n) for _ in range(n)]
        replicate_em = {}
        for mode in modes:
            values = correct[mode]
            value = sum(values[index] for index in indices) / n
            replicate_em[mode] = value
            bootstrap_em[mode].append(value)
        for baseline, candidate in pairs:
            bootstrap_delta[(baseline, candidate)].append(
                replicate_em[candidate] - replicate_em[baseline]
            )

    def fault_counts(mode: str) -> tuple[int, int]:
        injected = sum(
            int(grouped[mode][qid].get("fault_recovery", {}).get("fault_injection_count", 0))
            for qid in sample_ids
        )
        recovered = sum(
            int(grouped[mode][qid].get("fault_recovery", {}).get("recovered_fault_count", 0))
            for qid in sample_ids
        )
        return injected, recovered

    mode_results = {}
    for mode in modes:
        injected, recovered = fault_counts(mode)
        mode_results[mode] = {
            "sample_count": n,
            "correct_count": sum(correct[mode]),
            "exact_match": observed_em[mode],
            "exact_match_ci": _interval(bootstrap_em[mode], confidence_level),
            "model_calls_mean": sum(calls[mode]) / n,
            "latency_seconds_mean": sum(latency[mode]) / n,
            "fault_injection_count": injected,
            "recovered_fault_count": recovered,
            "recovery_rate": recovered / injected if injected else None,
        }
    comparisons = []
    for baseline, candidate in pairs:
        delta = observed_em[candidate] - observed_em[baseline]
        interval = _interval(bootstrap_delta[(baseline, candidate)], confidence_level)
        both_correct = sum(
            correct[baseline][i] == 1 and correct[candidate][i] == 1
            for i in range(n)
        )
        baseline_only = sum(
            correct[baseline][i] == 1 and correct[candidate][i] == 0
            for i in range(n)
        )
        candidate_only = sum(
            correct[baseline][i] == 0 and correct[candidate][i] == 1
            for i in range(n)
        )
        comparisons.append(
            {
                "baseline": baseline,
                "candidate": candidate,
                "delta_exact_match": delta,
                "delta_percentage_points": delta * 100.0,
                "delta_exact_match_ci": interval,
                "ci_excludes_zero": interval["lower"] > 0.0 or interval["upper"] < 0.0,
                "both_correct": both_correct,
                "baseline_only_correct": baseline_only,
                "candidate_only_correct": candidate_only,
                "neither_correct": n - both_correct - baseline_only - candidate_only,
                "delta_model_calls_mean": (
                    sum(calls[candidate]) / n - sum(calls[baseline]) / n
                ),
                "delta_latency_seconds_mean": (
                    sum(latency[candidate]) / n - sum(latency[baseline]) / n
                ),
            }
        )

    return {
        "schema_version": 1,
        "method": "sample_paired_percentile_bootstrap",
        "sample_count": n,
        "bootstrap_samples": bootstrap_samples,
        "confidence_level": confidence_level,
        "seed": seed,
        "small_sample_warning": n < 30,
        "modes": mode_results,
        "comparisons": comparisons,
        "interpretation_note": (
            "Percentile bootstrap intervals quantify sampling uncertainty; "
            "ci_excludes_zero is descriptive and not a substitute for a preregistered "
            "significance test or practical-importance threshold."
        ),
    }


def _format_interval(interval: Mapping[str, float], scale: float = 1.0) -> str:
    return f"[{interval['lower'] * scale:.2f}, {interval['upper'] * scale:.2f}]"


def render_gqa_comparison_markdown(comparison: Mapping[str, Any]) -> str:
    """Render a compact report suitable for experiment review or paper drafting."""
    confidence = float(comparison["confidence_level"]) * 100.0
    lines = [
        "# GQA Paired Comparison Report",
        "",
        (
            f"Samples: **{comparison['sample_count']}**; paired percentile bootstrap: "
            f"**{comparison['bootstrap_samples']}** replicates; seed: "
            f"**{comparison['seed']}**; confidence level: **{confidence:g}%**."
        ),
        "",
        "## Exact Match",
        "",
        "| Mode | Correct / N | EM (%) | EM CI (%) | Mean calls | Mean latency (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, result in comparison["modes"].items():
        lines.append(
            f"| {mode} | {result['correct_count']} / {result['sample_count']} "
            f"| {result['exact_match'] * 100:.2f} "
            f"| {_format_interval(result['exact_match_ci'], 100.0)} "
            f"| {result['model_calls_mean']:.3f} "
            f"| {result['latency_seconds_mean']:.4f} |"
        )
    lines.extend(["", "## Pairwise Deltas (Candidate - Baseline)", ""])
    if comparison["comparisons"]:
        lines.extend(
            [
                "| Baseline | Candidate | Δ EM (pp) | Δ CI (pp) | CI excludes 0 | Baseline only | Candidate only | Δ calls | Δ latency (s) |",
                "| --- | --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in comparison["comparisons"]:
            lines.append(
                f"| {row['baseline']} | {row['candidate']} "
                f"| {row['delta_percentage_points']:+.2f} "
                f"| {_format_interval(row['delta_exact_match_ci'], 100.0)} "
                f"| {'yes' if row['ci_excludes_zero'] else 'no'} "
                f"| {row['baseline_only_correct']} | {row['candidate_only_correct']} "
                f"| {row['delta_model_calls_mean']:+.3f} "
                f"| {row['delta_latency_seconds_mean']:+.4f} |"
            )
    else:
        lines.append("Only one mode is present; no pairwise delta is available.")

    if any(result["fault_injection_count"] for result in comparison["modes"].values()):
        lines.extend(
            [
                "",
                "## Fault Recovery",
                "",
                "| Mode | Injected faults | Recovered | Recovery rate (%) |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for mode, result in comparison["modes"].items():
            rate = result["recovery_rate"]
            lines.append(
                f"| {mode} | {result['fault_injection_count']} "
                f"| {result['recovered_fault_count']} "
                f"| {rate * 100:.2f} |" if rate is not None
                else f"| {mode} | 0 | 0 | — |"
            )
        lines.extend(
            [
                "",
                "Recovery means a later attempt of the same step passed the existing verifier; it does not imply a changed recovery strategy.",
            ]
        )

    if comparison.get("small_sample_warning"):
        lines.extend(
            [
                "",
                "> **Small-sample warning:** fewer than 30 paired samples; treat this as a smoke run, not paper evidence.",
            ]
        )
    lines.extend(
        [
            "",
            "Execution errors remain incorrect in EM. Intervals describe sampling uncertainty and do not by themselves establish practical importance or a mechanism-level claim.",
            "",
        ]
    )
    return "\n".join(lines)


def write_gqa_comparison(
    predictions: str | Path | Iterable[Mapping[str, Any]],
    output_dir: str | Path,
    *,
    bootstrap_samples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> Dict[str, Any]:
    """Compute and persist ``comparison.json`` and ``comparison.md``."""
    comparison = compare_gqa_predictions(
        predictions,
        bootstrap_samples=bootstrap_samples,
        confidence_level=confidence_level,
        seed=seed,
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "comparison.json"
    markdown_path = output / "comparison.md"
    json_path.write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(
        render_gqa_comparison_markdown(comparison),
        encoding="utf-8",
    )
    return {
        "comparison": comparison,
        "json_path": json_path,
        "markdown_path": markdown_path,
    }
