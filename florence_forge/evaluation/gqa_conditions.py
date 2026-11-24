"""Paired comparison across GQA conditions that reuse the same arm names."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from .gqa_comparison import load_gqa_prediction_records, write_gqa_comparison


_LABEL = re.compile(r"^[A-Za-z0-9_.-]+$")
_SHARED_CONFIG_KEYS = (
    "seed",
    "max_model_calls",
    "max_new_tokens",
    "num_beams",
    "max_retries",
)


def _read_manifest(shard: Path) -> Dict[str, Any]:
    path = shard / "manifest.json"
    if not path.is_file():
        raise ValueError(f"Missing GQA manifest: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"GQA manifest must be an object: {path}")
    return value


def compare_condition_shards(
    conditions: Sequence[Tuple[str, str | Path]],
    output: str | Path,
) -> Dict[str, Any]:
    """Prefix identical arm names by condition and compute paired statistics.

    Each shard must contain exactly one comparison mode and the same ordered
    question IDs. Fault settings may differ; model budget and decoding settings
    may not. Original rows remain untouched on disk.
    """
    if len(conditions) < 2:
        raise ValueError("At least two named GQA conditions are required")
    labels = [label for label, _ in conditions]
    if len(set(labels)) != len(labels):
        raise ValueError("GQA condition labels must be unique")
    for label in labels:
        if not _LABEL.fullmatch(label):
            raise ValueError(f"Invalid condition label {label!r}; use letters, digits, ._- only")

    records: List[Dict[str, Any]] = []
    manifests: List[Dict[str, Any]] = []
    source_modes: List[str] = []
    ordered_ids: List[str] | None = None
    for label, shard_value in conditions:
        shard = Path(shard_value).expanduser().resolve()
        rows = load_gqa_prediction_records(shard / "predictions.jsonl")
        if not rows:
            raise ValueError(f"GQA condition {label!r} has no predictions")
        modes = list(dict.fromkeys(str(row.get("comparison_mode") or row.get("mode") or "") for row in rows))
        if len(modes) != 1 or not modes[0]:
            raise ValueError(f"Condition {label!r} must contain exactly one named comparison mode")
        ids = [str(row.get("question_id") or "") for row in rows]
        if not all(ids) or len(set(ids)) != len(ids):
            raise ValueError(f"Condition {label!r} contains missing or duplicate question IDs")
        if ordered_ids is None:
            ordered_ids = ids
        elif ids != ordered_ids:
            raise ValueError(f"Condition {label!r} does not match the first condition's ordered question IDs")
        manifest = _read_manifest(shard)
        manifests.append(manifest)
        source_modes.append(modes[0])
        for source in rows:
            row = dict(source)
            row["source_comparison_mode"] = modes[0]
            row["condition"] = label
            row["comparison_mode"] = f"{label}:{modes[0]}"
            records.append(row)

    first_data = manifests[0].get("data", {})
    first_config = manifests[0].get("config", {})
    for (label, _), manifest in zip(conditions[1:], manifests[1:]):
        data = manifest.get("data", {})
        for key in ("sha256", "sample_ids_sha256"):
            if first_data.get(key) != data.get(key):
                raise ValueError(f"Condition {label!r} has a different data {key}")
        config = manifest.get("config", {})
        differences = {
            key: (first_config.get(key), config.get(key))
            for key in _SHARED_CONFIG_KEYS
            if first_config.get(key) != config.get(key)
        }
        if differences:
            raise ValueError(f"Condition {label!r} changes non-fault settings: {differences}")

    output_path = Path(output).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    predictions_path = output_path / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    comparison = write_gqa_comparison(
        records,
        output_path,
        bootstrap_samples=int(first_config.get("bootstrap_samples", 2000)),
        confidence_level=float(first_config.get("confidence_level", 0.95)),
        seed=int(first_config.get("bootstrap_seed", 42)),
    )
    condition_manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "analysis": "cross_condition_paired_comparison",
        "conditions": [
            {
                "label": label,
                "source_mode": source_mode,
                "shard": str(Path(shard).expanduser().resolve()),
                "manifest_sha256": hashlib.sha256(
                    (Path(shard).expanduser().resolve() / "manifest.json").read_bytes()
                ).hexdigest(),
            }
            for (label, shard), source_mode in zip(conditions, source_modes)
        ],
        "shared_data": first_data,
        "shared_config": {key: first_config.get(key) for key in _SHARED_CONFIG_KEYS},
        "fault_config_by_condition": [
            {
                "label": label,
                **{
                    key: manifest.get("config", {}).get(key)
                    for key in ("fault_rate", "fault_type", "fault_seed", "fault_tools", "fault_first_attempt_only")
                },
            }
            for (label, _), manifest in zip(conditions, manifests)
        ],
        "model_identity_note": (
            "Legacy shard manifests do not consistently record model identity. "
            "Verify matching frozen model hashes separately before scientific interpretation."
        ),
        "artifacts": {
            "predictions": predictions_path.name,
            "comparison_json": comparison["json_path"].name,
            "comparison_markdown": comparison["markdown_path"].name,
        },
    }
    manifest_path = output_path / "manifest.json"
    manifest_path.write_text(json.dumps(condition_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "predictions_path": predictions_path,
        "manifest_path": manifest_path,
        "comparison": comparison["comparison"],
    }
