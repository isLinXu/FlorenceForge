"""Auditable cost ledgers for GQA prediction artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from .gqa_comparison import load_gqa_prediction_records


def _percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    rank = min(len(ordered), max(1, math.ceil(probability * len(ordered))))
    return ordered[rank - 1]


def _row_cost(row: Mapping[str, Any], default_num_beams: int) -> Dict[str, Any]:
    logical_calls = int(row.get("model_calls") or 0)
    injected_calls = int(row.get("fault_recovery", {}).get("fault_injection_count", 0))
    forward_calls = logical_calls - injected_calls
    if logical_calls < 0 or injected_calls < 0 or forward_calls < 0:
        raise ValueError(f"Invalid call accounting for question {row.get('question_id')!r}")

    faulted_attempts = {
        (event.get("sub_task_index"), int(event.get("step_attempt", 0)))
        for event in row.get("fault_injections", [])
    }
    tool_forward_calls = 0
    beam_call_units = 0
    for step in row.get("trajectory", []):
        for action in step.get("action_history", []):
            key = (step.get("sub_task_index"), int(action.get("attempt", 0)))
            if key in faulted_attempts:
                continue
            tool_forward_calls += 1
            beam_call_units += int(action.get("backend_kwargs", {}).get("num_beams", default_num_beams))
    final_vqa_forward_calls = forward_calls - tool_forward_calls
    if final_vqa_forward_calls < 0:
        raise ValueError(f"Trajectory exceeds model call count for question {row.get('question_id')!r}")
    beam_call_units += final_vqa_forward_calls * default_num_beams
    measured = row.get("cost_metrics") or {}
    return {
        "question_id": row["question_id"],
        "image_id": row.get("image_id"),
        "source_comparison_mode": row.get("comparison_mode") or row.get("mode"),
        "correct": bool(row.get("correct")),
        "logical_model_calls": logical_calls,
        "injected_calls_without_model_forward": injected_calls,
        "actual_model_forward_calls": forward_calls,
        "tool_forward_calls": tool_forward_calls,
        "final_vqa_forward_calls": final_vqa_forward_calls,
        "beam_call_units": beam_call_units,
        "latency_seconds": float(row.get("latency_seconds") or 0.0),
        "generated_tokens_actual": measured.get("generated_tokens_actual"),
        "peak_memory_bytes": measured.get("peak_memory_bytes"),
        "peak_memory_scopes": list(measured.get("peak_memory_scopes", [])),
    }


def _condition_summary(label: str, rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    count = len(rows)
    correct = sum(bool(row["correct"]) for row in rows)
    logical = sum(int(row["logical_model_calls"]) for row in rows)
    injected = sum(int(row["injected_calls_without_model_forward"]) for row in rows)
    forwards = sum(int(row["actual_model_forward_calls"]) for row in rows)
    beam_units = sum(int(row["beam_call_units"]) for row in rows)
    latencies = [float(row["latency_seconds"]) for row in rows]
    token_coverage = sum(row["generated_tokens_actual"] is not None for row in rows)
    memory_coverage = sum(row["peak_memory_bytes"] is not None for row in rows)
    return {
        "condition": label,
        "sample_count": count,
        "correct_count": correct,
        "logical_model_calls_total": logical,
        "injected_calls_without_model_forward_total": injected,
        "actual_model_forward_calls_total": forwards,
        "actual_model_forward_calls_mean": forwards / count,
        "actual_model_forward_calls_per_correct": forwards / correct if correct else None,
        "beam_call_units_total": beam_units,
        "beam_call_units_mean": beam_units / count,
        "latency_seconds_total": sum(latencies),
        "latency_seconds_mean": sum(latencies) / count,
        "latency_seconds_p50": _percentile(latencies, 0.50),
        "latency_seconds_p95": _percentile(latencies, 0.95),
        "generated_tokens_actual_total": (
            sum(int(row["generated_tokens_actual"]) for row in rows) if token_coverage == count else None
        ),
        "generated_tokens_coverage": f"{token_coverage}/{count}",
        "peak_memory_bytes": (
            max(int(row["peak_memory_bytes"]) for row in rows) if memory_coverage == count else None
        ),
        "peak_memory_coverage": f"{memory_coverage}/{count}",
        "peak_memory_scopes": sorted({
            scope
            for row in rows
            for scope in row["peak_memory_scopes"]
        }),
    }


def build_gqa_cost_ledger(
    conditions: Sequence[Tuple[str, str | Path]],
    output: str | Path,
) -> Dict[str, Any]:
    """Write per-question and aggregate costs without inventing missing metrics.

    Actual forwards are derived exactly for artifacts produced by the current
    fault wrapper: injected calls return or raise before entering the backend.
    Beam-call units are a decoding-load proxy, not FLOPs or wall-clock time.
    """
    if not conditions:
        raise ValueError("At least one named GQA condition is required")
    labels = [label for label, _ in conditions]
    if len(set(labels)) != len(labels):
        raise ValueError("GQA cost condition labels must be unique")
    output_path = Path(output).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    ledger_rows: List[Dict[str, Any]] = []
    summaries = []
    for label, shard_value in conditions:
        shard = Path(shard_value).expanduser().resolve()
        manifest = json.loads((shard / "manifest.json").read_text(encoding="utf-8"))
        default_num_beams = int(manifest.get("config", {}).get("num_beams", 1))
        rows = load_gqa_prediction_records(shard / "predictions.jsonl")
        if not rows:
            raise ValueError(f"GQA cost condition {label!r} has no predictions")
        condition_rows = []
        for source in rows:
            cost = _row_cost(source, default_num_beams)
            cost["condition"] = label
            condition_rows.append(cost)
            ledger_rows.append(cost)
        summaries.append(_condition_summary(label, condition_rows))

    rows_path = output_path / "cost_per_question.jsonl"
    with rows_path.open("w", encoding="utf-8") as handle:
        for row in ledger_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    ledger = {
        "schema_version": 1,
        "conditions": summaries,
        "measurement_semantics": {
            "actual_model_forward_calls": (
                "logical_model_calls minus injected calls; exact for the current fault wrapper, "
                "which raises or returns before backend execution"
            ),
            "beam_call_units": "sum of num_beams over real generation calls; not FLOPs or latency",
            "generated_tokens_actual": "null unless all rows contain measured cost_metrics",
            "peak_memory_bytes": "null unless all rows contain measured cost_metrics",
            "latency_seconds": "existing per-question wall-clock measurements; excludes model loading",
        },
    }
    json_path = output_path / "cost_ledger.json"
    json_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# GQA Cost Ledger",
        "",
        "| Condition | N | Logical calls | Injected, no forward | Actual forwards | Beam-call units | Mean latency (s) | P95 latency (s) | Token coverage | Memory coverage | Memory scope |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in summaries:
        lines.append(
            f"| {row['condition']} | {row['sample_count']} | {row['logical_model_calls_total']} "
            f"| {row['injected_calls_without_model_forward_total']} "
            f"| {row['actual_model_forward_calls_total']} | {row['beam_call_units_total']} "
            f"| {row['latency_seconds_mean']:.4f} | {row['latency_seconds_p95']:.4f} "
            f"| {row['generated_tokens_coverage']} | {row['peak_memory_coverage']} "
            f"| {', '.join(row['peak_memory_scopes']) or 'unmeasured'} |"
        )
    lines.extend([
        "",
        "Actual forwards exclude injected calls that never entered the model backend. Beam-call units are a decoding-load proxy, not FLOPs. Missing token and memory measurements remain null rather than being estimated. Device peak memory and process RSS sampled peak are distinct, non-interchangeable scopes.",
        "",
    ])
    markdown_path = output_path / "cost_ledger.md"
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "ledger": ledger,
        "json_path": json_path,
        "markdown_path": markdown_path,
        "rows_path": rows_path,
    }
