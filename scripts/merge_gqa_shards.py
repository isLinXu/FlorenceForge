#!/usr/bin/env python3
"""Merge aligned GQA strategy shards and regenerate paired experiment reports."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from florence_forge.evaluation.agentic_gqa_benchmark import _metrics
from florence_forge.evaluation.gqa_comparison import write_gqa_comparison


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def merge_shards(
    shard_dirs: List[Path],
    output: Path,
    *,
    require_aligned_samples: bool = True,
) -> Dict[str, Any]:
    if not shard_dirs:
        raise ValueError("At least one GQA shard is required")
    records: List[Dict[str, Any]] = []
    manifests = []
    comparison_modes = []
    for shard in shard_dirs:
        manifest = _read_json(shard / "manifest.json")
        manifests.append(manifest)
        with (shard / "predictions.jsonl").open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        if not rows:
            raise ValueError(f"GQA shard has no predictions: {shard}")
        for row in rows:
            mode = row["comparison_mode"]
            if row["mode"] != "direct":
                mode = f"{row['mode']}:{row['recovery_strategy']}"
                row["comparison_mode"] = mode
            if mode not in comparison_modes:
                comparison_modes.append(mode)
            records.append(row)

    first_config = manifests[0]["config"]
    shared_keys = (
        "max_samples",
        "seed",
        "max_model_calls",
        "max_new_tokens",
        "num_beams",
        "bootstrap_samples",
        "confidence_level",
        "bootstrap_seed",
        "max_retries",
        "fault_rate",
        "fault_type",
        "fault_seed",
        "fault_tools",
        "fault_first_attempt_only",
    )
    for manifest in manifests[1:]:
        differences = {
            key: (first_config.get(key), manifest["config"].get(key))
            for key in shared_keys
            if first_config.get(key) != manifest["config"].get(key)
        }
        if differences:
            raise ValueError(f"Incompatible GQA shard configurations: {differences}")
        if (
            require_aligned_samples
            and manifest["data"]["sample_ids_sha256"] != manifests[0]["data"]["sample_ids_sha256"]
        ):
            raise ValueError("GQA shards do not contain the same ordered sample IDs")

    output.mkdir(parents=True, exist_ok=True)
    predictions_path = output / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    metrics = {
        "primary_metric": "exact_match_normalized_answer",
        "modes": {
            mode: _metrics([row for row in records if row["comparison_mode"] == mode])
            for mode in comparison_modes
        },
    }
    metrics_path = output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    comparison = write_gqa_comparison(
        records,
        output,
        bootstrap_samples=first_config["bootstrap_samples"],
        confidence_level=first_config["confidence_level"],
        seed=first_config["bootstrap_seed"],
    )
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "merged_from": [str(path.resolve()) for path in shard_dirs],
        "config": {
            **first_config,
            "modes": list(dict.fromkeys(row["mode"] for row in records)),
            "recovery_strategies": list(
                dict.fromkeys(
                    row["recovery_strategy"]
                    for row in records
                    if row["recovery_strategy"] != "none"
                )
            ),
        },
        "data": manifests[0]["data"],
        "source_manifests": manifests,
        "artifacts": {
            "predictions": predictions_path.name,
            "metrics": metrics_path.name,
            "comparison_json": comparison["json_path"].name,
            "comparison_markdown": comparison["markdown_path"].name,
        },
        "merge_note": (
            "Each arm ran independently with the same ordered samples, model, "
            "fault seed, and budgets. Latencies include per-arm model execution "
            "but exclude model loading, consistently with the original runner."
        ),
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "predictions_path": predictions_path,
        "metrics_path": metrics_path,
        "manifest_path": manifest_path,
        "comparison": comparison["comparison"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("shards", nargs="+", type=Path)
    args = parser.parse_args()
    result = merge_shards(args.shards, args.output.resolve())
    print(f"Merged {len(args.shards)} shards into {args.output.resolve()}")
    for mode, values in result["comparison"]["modes"].items():
        print(f"{mode}: EM={values['exact_match']:.4f}, n={values['sample_count']}")


if __name__ == "__main__":
    main()
