#!/usr/bin/env python3
"""Run a GQA arm in resumable batches, then merge its prediction artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from florence_forge.evaluation.gqa_dataset import load_gqa_examples
from merge_gqa_shards import merge_shards


ARMS = {
    "direct": ("direct", "retry"),
    "fixed_retry": ("fixed_pipeline", "retry"),
    "fixed_corrective": ("fixed_pipeline", "corrective"),
    "agentic_retry": ("agentic", "retry"),
    "agentic_corrective": ("agentic", "corrective"),
}


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _sample_ids_digest(examples: list) -> str:
    payload = json.dumps(
        [example.question_id for example in examples],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=tuple(ARMS), required=True)
    parser.add_argument("--protocol", type=Path, help="Frozen protocol; disables overrides")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--backend-name", default="paligemma")
    parser.add_argument("--max-model-calls", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gqa-max-retries", type=int, default=1)
    parser.add_argument("--fault-rate", type=float, default=1.0)
    parser.add_argument("--fault-type", default="error")
    parser.add_argument("--fault-seed", type=int, default=42)
    parser.add_argument("--fault-tool", action="append")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    protocol_info = None
    if args.protocol:
        defaults = {
            action.dest: action.default
            for action in parser._actions
            if action.dest not in {"arm", "protocol", "help"}
        }
        overrides = [
            dest for dest, default in defaults.items()
            if getattr(args, dest) != default
        ]
        if overrides:
            raise ValueError(
                "Frozen protocol cannot be combined with overrides: "
                + ", ".join(sorted(overrides))
            )
        from florence_forge.evaluation.gqa_protocol import validate_protocol

        protocol_path = args.protocol.expanduser().resolve()
        validated = validate_protocol(protocol_path, root)
        protocol = validated["protocol"]
        if args.arm not in protocol["execution"]["arms"]:
            raise ValueError(f"Arm {args.arm} is not in the frozen protocol")
        execution = protocol["execution"]
        for dest, value in execution.items():
            if dest not in {"arms", "output_root", "fault_tools"}:
                setattr(args, dest, value)
        args.model = root / protocol["model"]["directory"]
        args.data = validated["data_path"]
        args.image_root = validated["image_root"]
        args.output_root = validated["output_root"]
        args.fault_tool = execution["fault_tools"]
        protocol_info = {
            "path": str(protocol_path),
            "sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
            "protocol_id": protocol["protocol_id"],
        }
    else:
        missing = [
            name for name in ("model", "data", "image_root", "output_root")
            if getattr(args, name) is None
        ]
        if missing:
            parser.error("missing required arguments: " + ", ".join(missing))
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")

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
            if [row["question_id"] for row in rows] == expected_ids:
                print(f"Skipping complete {args.arm} batch {index}: {len(rows)} rows", flush=True)
                continue

        _write_json(
            batch_data,
            [
                {"questionId": example.question_id, **example.raw_metadata}
                for example in batch
            ],
        )
        command = [
            str(root / ".venv" / "bin" / "florence-forge"),
            "eval",
            "--model", str(model),
            "--data", str(batch_data),
            "--output", str(batch_output),
            "--device", args.device,
            "--benchmark", "gqa",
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
        ]
        for tool in args.fault_tool or ["DETAILED_CAPTION"]:
            command.extend(["--fault-tool", tool])
        print(f"Running {args.arm} batch {index + 1}/{len(batches)}", flush=True)
        subprocess.run(command, cwd=root, check=True)

    arm_output = output_root / "shards" / args.arm
    merge_shards(batch_dirs, arm_output, require_aligned_samples=False)
    rows = [json.loads(line) for line in (arm_output / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line]
    expected_ids = [example.question_id for example in examples]
    if [row["question_id"] for row in rows] != expected_ids:
        raise RuntimeError(f"Merged {args.arm} sample IDs do not match the full ordered dataset")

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
    if protocol_info:
        manifest["frozen_protocol"] = protocol_info
    _write_json(manifest_path, manifest)
    print(f"Completed {args.arm}: {len(rows)} predictions in {arm_output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
