"""Resumable final-VQA replay over frozen GQA tool trajectories."""

from __future__ import annotations

import hashlib
import json
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping

from PIL import Image

from .agentic_gqa_benchmark import _metrics, default_gqa_vqa_predict
from .gqa_answer_interface import (
    answer_spec_record,
    build_gqa_answer_prompt,
    validate_gqa_answer_format,
)
from .gqa_comparison import load_gqa_prediction_records
from .gqa_dataset import load_gqa_examples, normalize_gqa_answer


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_jsonl(path: Path, rows: List[Mapping[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(path)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    return load_gqa_prediction_records(path)


def _empty_cost() -> Dict[str, Any]:
    return {
        "actual_model_forward_calls": None,
        "generated_tokens_actual": None,
        "peak_memory_bytes": None,
        "peak_memory_scopes": [],
        "generation_latency_seconds": None,
        "cost_event_sequences": [],
    }


def _event_cost(events: List[Mapping[str, Any]]) -> Dict[str, Any]:
    tokens = [event.get("generated_tokens_actual") for event in events]
    peaks = [int(event["peak_memory_bytes"]) for event in events if event.get("peak_memory_bytes") is not None]
    return {
        "actual_model_forward_calls": len(events),
        "generated_tokens_actual": sum(int(value) for value in tokens) if tokens and all(value is not None for value in tokens) else None,
        "peak_memory_bytes": max(peaks) if peaks else None,
        "peak_memory_scopes": sorted({str(event.get("peak_memory_scope")) for event in events if event.get("peak_memory_scope")}),
        "generation_latency_seconds": sum(float(event.get("latency_seconds") or 0.0) for event in events),
        "cost_event_sequences": [int(event["sequence"]) for event in events],
    }


def _interface_summary(rows: List[Mapping[str, Any]], specs: Mapping[str, Any]) -> Dict[str, Any]:
    by_type: Dict[str, Dict[str, int]] = {}
    for row in rows:
        spec = specs[row["question_id"]]
        bucket = by_type.setdefault(spec.kind, {"sample_count": 0, "format_valid_count": 0})
        bucket["sample_count"] += 1
        bucket["format_valid_count"] += int(validate_gqa_answer_format(row.get("prediction"), spec))
    valid = sum(bucket["format_valid_count"] for bucket in by_type.values())
    return {
        "sample_count": len(rows),
        "correct_count": sum(bool(row.get("correct")) for row in rows),
        "exact_match": sum(bool(row.get("correct")) for row in rows) / len(rows) if rows else None,
        "format_valid_count": valid,
        "format_valid_rate": valid / len(rows) if rows else None,
        "over_4_word_count": sum(len(str(row.get("prediction") or "").split()) > 4 for row in rows),
        "via_count": sum(normalize_gqa_answer(row.get("prediction")) == "via" for row in rows),
        "empty_prediction_count": sum(not row.get("prediction") for row in rows),
        "execution_error_count": sum(bool(row.get("error")) for row in rows),
        "by_type": by_type,
    }


def _load_oracle_contexts(
    path: Path,
    examples: List[Any],
    source_manifest: Mapping[str, Any],
    *,
    max_new_tokens: int,
    num_beams: int,
    evidence_mode: str,
) -> tuple[Dict[str, Mapping[str, Any]], Dict[str, Any]]:
    config = source_manifest.get("config", {})
    if config.get("answer_interface") != "question_type":
        raise ValueError("Oracle replay requires a frozen question-type source replay")
    if config.get("max_new_tokens") != max_new_tokens or config.get("num_beams") != num_beams:
        raise ValueError("Oracle replay decoding configuration differs from its baseline")
    records = _read_jsonl(path)
    if [row.get("question_id") for row in records] != [example.question_id for example in examples]:
        raise ValueError("Oracle evidence and replay data have different ordered question IDs")
    contexts = {}
    for example, record in zip(examples, records):
        if record.get("image_id") != example.image_id:
            raise ValueError(f"Oracle evidence image mismatch for {example.question_id}")
        if record.get("mode", "oracle_full") != evidence_mode:
            raise ValueError(f"Oracle evidence mode mismatch for {example.question_id}")
        unsigned = {key: value for key, value in record.items() if key != "evidence_sha256"}
        expected = hashlib.sha256(json.dumps(
            unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest()
        if record.get("evidence_sha256") != expected:
            raise ValueError(f"Oracle evidence hash mismatch for {example.question_id}")
        policy = record.get("input_policy", {})
        if policy.get("gold_answer_used") is not False or policy.get("whole_graph_fallback") is not False:
            raise ValueError(f"Oracle evidence policy mismatch for {example.question_id}")
        if not isinstance(record.get("evidence_text"), str):
            raise ValueError(f"Oracle evidence text missing for {example.question_id}")
        contexts[example.question_id] = record
    return contexts, {
        "mode": evidence_mode,
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "record_count": len(records),
        "context_replacement_only": True,
        "diagnostic_upper_bound_not_deployable": True,
    }


def replay_gqa_final_answers(
    backend: Any,
    data_path: str | Path,
    source_shard: str | Path,
    output: str | Path,
    *,
    image_root: str | Path,
    max_new_tokens: int = 16,
    num_beams: int = 1,
    seed: int = 42,
    oracle_evidence_path: str | Path | None = None,
    evidence_mode: str = "oracle_full",
) -> Dict[str, Any]:
    """Replace only final answers; replay costs are not end-to-end costs."""
    if evidence_mode not in {"oracle_full", "oracle_target_order"}:
        raise ValueError(f"Unsupported Oracle evidence mode: {evidence_mode}")
    data = Path(data_path).expanduser().resolve()
    source = Path(source_shard).expanduser().resolve()
    output_path = Path(output).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    examples = load_gqa_examples(data, image_root=image_root, seed=seed)
    source_rows = _read_jsonl(source / "predictions.jsonl")
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if [row["question_id"] for row in source_rows] != [example.question_id for example in examples]:
        raise ValueError("Source shard and replay data have different ordered question IDs")
    if source_manifest.get("data", {}).get("sha256") != hashlib.sha256(data.read_bytes()).hexdigest():
        raise ValueError("Source shard data hash does not match replay data")
    oracle_contexts = None
    oracle_metadata = None
    if oracle_evidence_path is not None:
        oracle_contexts, oracle_metadata = _load_oracle_contexts(
            Path(oracle_evidence_path).expanduser().resolve(),
            examples,
            source_manifest,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            evidence_mode=evidence_mode,
        )

    predictions_path = output_path / "predictions.jsonl"
    events_path = output_path / "cost_events.jsonl"
    existing_rows = _read_jsonl(predictions_path)
    existing_ids = [row["question_id"] for row in existing_rows]
    expected_prefix = [example.question_id for example in examples[:len(existing_rows)]]
    if existing_ids != expected_prefix:
        raise ValueError("Resumable replay predictions are not an ordered prefix of the input")
    rows = list(existing_rows)
    existing_events = _read_jsonl(events_path)
    if getattr(backend, "events", None) is not None:
        backend.events = existing_events
    specs = {
        example.question_id: build_gqa_answer_prompt(
            example.question,
            None,
            answer_interface="question_type",
            question_metadata=example.raw_metadata,
        )[1]
        for example in examples
    }

    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "analysis": (
            "e8_oracle_target_order_final_vqa_replay_over_frozen_e6"
            if evidence_mode == "oracle_target_order" and oracle_contexts is not None
            else "e6_oracle_full_final_vqa_replay_over_frozen_e7_trajectories"
            if oracle_contexts is not None
            else "e7_final_vqa_replay_over_frozen_fixed_trajectories"
        ),
        "config": {
            **source_manifest.get("config", {}),
            "max_samples": len(examples),
            "answer_interface": "question_type",
            "replay_max_model_calls_per_sample": 1,
        },
        "data": source_manifest.get("data", {}),
        "code": source_manifest.get("code", {}),
        "environment": source_manifest.get("environment", {}),
        "source_replay": {
            "shard": str(source),
            "manifest_sha256": hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest(),
            "tool_trajectories_reexecuted": False,
            "source_timeouts_replayed": False,
        },
        "answer_interface": {
            "name": "question_type",
            "mechanism": "prompt_and_surface_validation",
            "hard_constrained_decoding": False,
            "gold_answer_used": False,
            "semantic_answer_correction": False,
        },
        "cost_measurement": {
            "schema_version": 1,
            "scope": "final_vqa_replay_only_not_end_to_end",
            "events": events_path.name,
            "source_timeout_costs": None,
        },
        "artifacts": {
            "predictions": predictions_path.name,
            "metrics": "metrics.json",
            "interface_metrics": "interface_metrics.json",
            "cost_events": events_path.name,
        },
    }
    if oracle_metadata is not None:
        manifest["oracle_evidence"] = oracle_metadata
    _write_json(output_path / "manifest.json", manifest)

    for index, (example, source_row) in enumerate(zip(examples, source_rows)):
        if index < len(rows):
            if oracle_contexts is not None:
                expected_hash = oracle_contexts[example.question_id]["evidence_sha256"]
                actual_hash = rows[index].get("oracle_evidence", {}).get("evidence_sha256")
                if actual_hash != expected_hash:
                    raise ValueError("Resumable replay rows use different Oracle evidence")
            continue
        row = deepcopy(source_row)
        for key in ("prediction", "correct", "model_calls", "tool_calls", "retries", "latency_seconds", "cost_metrics"):
            row[f"source_{key}"] = deepcopy(source_row.get(key))
        context = str(source_row.get("result", {}).get("final_answer") or "") or None
        if oracle_contexts is not None:
            oracle = oracle_contexts[example.question_id]
            context = oracle["evidence_text"]
            row["oracle_evidence"] = {
                "mode": evidence_mode,
                "evidence_sha256": oracle["evidence_sha256"],
                **oracle["coverage"],
            }
            row["replay_context"] = evidence_mode
        started = time.perf_counter()
        event_start = len(getattr(backend, "events", []))
        error = None
        prediction = ""
        replayed = not bool(source_row.get("error"))
        if replayed:
            try:
                with Image.open(example.image_path) as opened:
                    image = opened.convert("RGB")
                    prediction = default_gqa_vqa_predict(
                        backend,
                        image,
                        example.question,
                        context,
                        max_new_tokens=max_new_tokens,
                        num_beams=num_beams,
                        answer_interface="question_type",
                        question_metadata=example.raw_metadata,
                    )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        else:
            prediction = str(source_row.get("prediction") or "")
            error = source_row.get("error")
        events = list(getattr(backend, "events", [])[event_start:])
        spec = specs[example.question_id]
        row.update({
            "prediction": prediction,
            "normalized_prediction": normalize_gqa_answer(prediction),
            "correct": normalize_gqa_answer(prediction) == row["normalized_gold"] and not error,
            "model_calls": len(events) if replayed else 0,
            "tool_calls": 0,
            "retries": 0,
            "latency_seconds": time.perf_counter() - started if replayed else 0.0,
            "cost_metrics": _event_cost(events) if replayed else _empty_cost(),
            "error": error,
            "error_origin": source_row.get("error_origin") if not replayed else ("final_vqa_replay" if error else None),
            "answer_interface": {
                "name": "question_type",
                **answer_spec_record(spec),
                "format_valid": validate_gqa_answer_format(prediction, spec),
            },
            "replay_status": "completed" if replayed and not error else ("failed" if replayed else "source_error_preserved"),
            "cost_measurement_scope": "final_vqa_replay_only_not_end_to_end",
        })
        rows.append(row)
        _write_jsonl(predictions_path, rows)
        if callable(getattr(backend, "write_events", None)):
            backend.write_events(events_path)
        label = (
            "E8 target order" if evidence_mode == "oracle_target_order"
            else "E6 oracle" if oracle_contexts is not None
            else "E7 replay"
        )
        print(f"{label} {len(rows)}/{len(examples)} {example.question_id}: {prediction!r}", flush=True)

    baseline_summary = _interface_summary(source_rows, specs)
    candidate_summary = _interface_summary(rows, specs)
    baseline_key = (
        "baseline_oracle_full" if evidence_mode == "oracle_target_order" and oracle_contexts is not None
        else "baseline_e7_question_type" if oracle_contexts is not None
        else "baseline_current"
    )
    candidate_key = (
        "candidate_oracle_target_order" if evidence_mode == "oracle_target_order" and oracle_contexts is not None
        else "candidate_oracle_full" if oracle_contexts is not None
        else "candidate_question_type"
    )
    interface_metrics = {
        "scope": (
            "oracle_context_only_replay; candidate calls, latency, tokens and memory are final-VQA-only"
            if oracle_contexts is not None
            else "answer_only_replay; candidate calls, latency, tokens and memory are final-VQA-only"
        ),
        "constraint_mechanism": "prompt_and_surface_validation_not_hard_decoding",
        baseline_key: baseline_summary,
        candidate_key: candidate_summary,
        "changed_prediction_count": sum(
            before.get("prediction") != after.get("prediction") for before, after in zip(source_rows, rows)
        ),
        "baseline_only_correct_count": sum(
            before.get("correct") and not after.get("correct") for before, after in zip(source_rows, rows)
        ),
        "candidate_only_correct_count": sum(
            after.get("correct") and not before.get("correct") for before, after in zip(source_rows, rows)
        ),
        "source_errors_preserved_count": sum(row["replay_status"] == "source_error_preserved" for row in rows),
    }
    _write_json(output_path / "interface_metrics.json", interface_metrics)
    _write_json(output_path / "metrics.json", {
        "primary_metric": "exact_match_normalized_answer",
        "modes": {"fixed_pipeline:retry": _metrics(rows)},
        "answer_interface_summary": candidate_summary,
        "cost_scope": "final_vqa_replay_only_not_end_to_end",
    })
    return {
        "predictions_path": predictions_path,
        "manifest_path": output_path / "manifest.json",
        "interface_metrics_path": output_path / "interface_metrics.json",
        "interface_metrics": interface_metrics,
    }
