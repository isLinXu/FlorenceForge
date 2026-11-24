#!/usr/bin/env python3
"""Run resumable GQA diagnostic batches with measured generation costs."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from florence_forge.evaluation.gqa_dataset import load_gqa_examples
from merge_gqa_shards import merge_shards
from run_gqa_batched import ARMS, _sample_ids_digest, _write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=tuple(ARMS), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--backend-name", default="paligemma")
    parser.add_argument("--max-model-calls", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gqa-max-retries", type=int, default=1)
    parser.add_argument("--fault-rate", type=float, default=0.0)
    parser.add_argument("--fault-type", default="error")
    parser.add_argument("--fault-seed", type=int, default=42)
    parser.add_argument("--fault-tool", action="append")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--memory-sampling-interval", type=float, default=0.01)
    args = parser.parse_args()
    if args.batch_size < 1 or args.memory_sampling_interval <= 0:
        raise ValueError("batch-size and memory-sampling-interval must be positive")

    root = Path(__file__).resolve().parents[1]
    model = args.model.expanduser().resolve()
    data = args.data.expanduser().resolve()
    image_root = args.image_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    examples = load_gqa_examples(data, image_root=image_root, seed=args.seed)
    if not examples:
        raise ValueError("No GQA examples found")

    batch_data_root = output_root / "batch_data"
    batch_run_root = output_root / "batch_runs" / args.arm
    batch_data_root.mkdir(parents=True, exist_ok=True)
    batches = [examples[start:start + args.batch_size] for start in range(0, len(examples), args.batch_size)]
    batch_dirs = []
    mode, strategy = ARMS[args.arm]
    for index, batch in enumerate(batches):
        batch_data = batch_data_root / f"batch_{index:02d}.json"
        batch_output = batch_run_root / f"batch_{index:02d}"
        batch_dirs.append(batch_output)
        expected_ids = [example.question_id for example in batch]
        predictions = batch_output / "predictions.jsonl"
        manifest_path = batch_output / "manifest.json"
        if predictions.is_file() and manifest_path.is_file():
            rows = [json.loads(line) for line in predictions.read_text(encoding="utf-8").splitlines() if line]
            if [row["question_id"] for row in rows] == expected_ids and all("cost_metrics" in row for row in rows):
                print(f"Skipping complete instrumented {args.arm} batch {index}", flush=True)
                continue

        _write_json(batch_data, [{"questionId": example.question_id, **example.raw_metadata} for example in batch])
        command = [
            str(root / ".venv" / "bin" / "python"),
            str(root / "scripts" / "run_gqa_cost_instrumented.py"),
            "--model", str(model),
            "--data", str(batch_data),
            "--output", str(batch_output),
            "--device", args.device,
            "--image-root", str(image_root),
            "--backend-name", args.backend_name,
            "--gqa-mode", mode,
            "--recovery-strategy", strategy,
            "--max-model-calls", str(args.max_model_calls),
            "--max-new-tokens", str(args.max_new_tokens),
            "--num-beams", str(args.num_beams),
            "--seed", str(args.seed),
            "--gqa-max-retries", str(args.gqa_max_retries),
            "--fault-rate", str(args.fault_rate),
            "--fault-type", args.fault_type,
            "--fault-seed", str(args.fault_seed),
            "--bootstrap-samples", str(args.bootstrap_samples),
            "--confidence-level", str(args.confidence_level),
            "--bootstrap-seed", str(args.bootstrap_seed),
            "--memory-sampling-interval", str(args.memory_sampling_interval),
        ]
        for tool in args.fault_tool or ["DETAILED_CAPTION"]:
            command.extend(["--fault-tool", tool])
        print(f"Running instrumented {args.arm} batch {index + 1}/{len(batches)}", flush=True)
        subprocess.run(command, cwd=root, check=True)

    arm_output = output_root / "shards" / args.arm
    merge_shards(batch_dirs, arm_output, require_aligned_samples=False)
    rows = [json.loads(line) for line in (arm_output / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line]
    expected_ids = [example.question_id for example in examples]
    if [row["question_id"] for row in rows] != expected_ids:
        raise RuntimeError("Merged sample IDs do not match the ordered dataset")
    if not all("cost_metrics" in row for row in rows):
        raise RuntimeError("Some merged rows lack measured cost metrics")

    manifest_path = arm_output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["config"]["max_samples"] = len(examples)
    manifest["data"] = {
        "path": str(data),
        "sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        "image_root": str(image_root),
        "sample_count": len(examples),
        "sample_ids_sha256": _sample_ids_digest(examples),
    }
    manifest["batch_execution"] = {
        "arm": args.arm,
        "batch_size": args.batch_size,
        "batch_directories": [str(path.resolve()) for path in batch_dirs],
    }
    manifest["cost_measurement"] = {
        "schema_version": 1,
        "instrumented": True,
        "generated_tokens": "returned token sequences, excluding decoder-only prompts",
        "peak_memory": "CUDA device peak or sampled process RSS; see per-question scopes",
        "memory_sampling_interval_seconds": args.memory_sampling_interval,
        "events_per_batch": [str(path / "cost_events.jsonl") for path in batch_dirs],
    }
    _write_json(manifest_path, manifest)
    print(f"Completed instrumented {args.arm}: {len(rows)} predictions in {arm_output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
