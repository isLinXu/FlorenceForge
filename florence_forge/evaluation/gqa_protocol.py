"""Create and enforce frozen, development-disjoint GQA evaluation protocols."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence


CODE_FILES = (
    "florence_forge/agentic/agentic_orchestrator.py",
    "florence_forge/core/model.py",
    "florence_forge/core/visual_primitives.py",
    "florence_forge/evaluation/agentic_gqa_benchmark.py",
    "florence_forge/evaluation/gqa_comparison.py",
    "florence_forge/evaluation/gqa_dataset.py",
    "florence_forge/evaluation/gqa_fault_injection.py",
    "florence_forge/evaluation/gqa_protocol.py",
    "scripts/merge_gqa_shards.py",
    "scripts/prepare_gqa_subset.py",
    "scripts/run_gqa_batched.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def question_ids_digest(question_ids: Sequence[str]) -> str:
    payload = json.dumps(sorted(map(str, question_ids)), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _read_json(path: Path) -> Dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _relative_path(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"Protocol paths must stay inside the workspace: {path}") from exc


def _workspace_path(root: Path, value: str) -> Path:
    path = (root / value).resolve()
    _relative_path(root, path)
    return path


def _hash_files(root: Path, paths: Sequence[Path]) -> Dict[str, str]:
    return {_relative_path(root, path): sha256_file(path) for path in paths}


def _verify_hashes(root: Path, expected: Mapping[str, str], label: str) -> None:
    for relative, expected_hash in expected.items():
        path = _workspace_path(root, relative)
        if not path.is_file():
            raise ValueError(f"Missing {label} file: {relative}")
        actual = sha256_file(path)
        if actual != expected_hash:
            raise ValueError(
                f"Frozen {label} hash mismatch for {relative}: "
                f"expected {expected_hash}, got {actual}"
            )


def create_protocol(
    root: Path,
    development_manifests: Sequence[Path],
    *,
    sample_count: int = 512,
    selection_seed: int = 20261027,
) -> Dict[str, Any]:
    """Freeze code, model files, execution settings, and sampling rules."""
    root = root.resolve()
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    excluded_ids = set()
    development = []
    for path in development_manifests:
        manifest = _read_json(path)
        question_ids = manifest.get("question_ids")
        if not isinstance(question_ids, list) or not question_ids:
            raise ValueError(f"Development subset has no question_ids: {path}")
        excluded_ids.update(map(str, question_ids))
        development.append({
            "path": _relative_path(root, path),
            "sha256": sha256_file(path),
            "question_ids_sha256": question_ids_digest(question_ids),
        })

    model_dir = root / "models" / "paligemma-3b-mix-224"
    model_files = sorted(path for path in model_dir.rglob("*") if path.is_file())
    if not model_files:
        raise ValueError(f"No model files found in {model_dir}")
    data_dir = f"data/gqa/val_balanced_holdout_seed{selection_seed}_n{sample_count}"
    return {
        "schema_version": 1,
        "protocol_id": "gqa-paligemma-holdout-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "awaiting_data_binding",
        "data": {
            "directory": data_dir,
            "questions": f"{data_dir}/questions.json",
            "subset_manifest": f"{data_dir}/subset_manifest.json",
            "split": "val_balanced",
            "sample_count": sample_count,
            "selection_seed": selection_seed,
            "excluded_question_ids": sorted(excluded_ids),
            "excluded_question_ids_sha256": question_ids_digest(sorted(excluded_ids)),
            "questions_sha256": None,
            "subset_manifest_sha256": None,
            "question_ids_sha256": None,
        },
        "development_manifests": development,
        "model": {
            "directory": _relative_path(root, model_dir),
            "files_sha256": _hash_files(root, model_files),
        },
        "code_files_sha256": _hash_files(
            root, [root / relative for relative in CODE_FILES]
        ),
        "execution": {
            "arms": [
                "direct",
                "fixed_retry",
                "fixed_corrective",
                "agentic_retry",
                "agentic_corrective",
            ],
            "output_root": f"runs/gqa_holdout_seed{selection_seed}_n{sample_count}",
            "batch_size": 8,
            "device": "mps",
            "backend_name": "paligemma",
            "max_model_calls": 5,
            "max_new_tokens": 16,
            "num_beams": 1,
            "seed": 42,
            "gqa_max_retries": 1,
            "fault_rate": 1.0,
            "fault_type": "error",
            "fault_seed": 42,
            "fault_tools": ["DETAILED_CAPTION"],
            "bootstrap_samples": 2000,
            "confidence_level": 0.95,
            "bootstrap_seed": 42,
        },
        "analysis": {
            "primary_endpoint": "paired exact-match difference",
            "primary_comparisons": [
                ["agentic:retry", "agentic:corrective"],
            ],
            "secondary_comparisons": [
                ["fixed_pipeline:retry", "fixed_pipeline:corrective"],
                ["fixed_pipeline:corrective", "agentic:corrective"],
            ],
            "descriptive_baseline": "direct",
            "minimum_important_difference_pp": 5.0,
            "decision_rule": (
                "Require the paired 95% CI to exclude zero and the observed "
                "improvement to be at least 5 pp, without extra model-call budget."
            ),
            "development_only": True,
            "post_hoc_changes_require_new_holdout": True,
        },
    }


def _validate_static(protocol: Mapping[str, Any], root: Path) -> None:
    _verify_hashes(root, protocol["code_files_sha256"], "code")
    _verify_hashes(root, protocol["model"]["files_sha256"], "model")
    for item in protocol["development_manifests"]:
        path = _workspace_path(root, item["path"])
        if sha256_file(path) != item["sha256"]:
            raise ValueError(f"Development manifest changed: {item['path']}")


def _validate_subset(protocol: Mapping[str, Any], root: Path) -> Dict[str, Any]:
    data = protocol["data"]
    data_dir = _workspace_path(root, data["directory"])
    questions_path = _workspace_path(root, data["questions"])
    manifest_path = _workspace_path(root, data["subset_manifest"])
    manifest = _read_json(manifest_path)
    questions = _read_json(questions_path)
    question_ids = list(map(str, questions))
    expected_excluded = set(data["excluded_question_ids"])
    selection = manifest.get("selection", {})
    if selection.get("seed") != data["selection_seed"]:
        raise ValueError("Holdout selection seed differs from the frozen protocol")
    if selection.get("max_samples") != data["sample_count"]:
        raise ValueError("Holdout sample count differs from the frozen protocol")
    if set(map(str, selection.get("excluded_question_ids", []))) != expected_excluded:
        raise ValueError("Holdout exclusions differ from the frozen protocol")
    if selection.get("excluded_question_ids_sha256") != data["excluded_question_ids_sha256"]:
        raise ValueError("Holdout exclusion digest differs from the frozen protocol")
    if len(question_ids) != data["sample_count"] or len(set(question_ids)) != len(question_ids):
        raise ValueError("Holdout question IDs are missing or duplicated")
    if manifest.get("question_ids") != question_ids:
        raise ValueError("Subset manifest question IDs do not match questions.json")
    if expected_excluded.intersection(question_ids):
        raise ValueError("Holdout contains development questions")
    questions_hash = sha256_file(questions_path)
    if manifest.get("questions_sha256") != questions_hash:
        raise ValueError("Subset manifest does not match questions.json")

    image_root = data_dir / "images"
    image_hashes = manifest.get("images_sha256", {})
    if manifest.get("image_ids") != sorted(image_hashes):
        raise ValueError("Subset manifest image IDs are inconsistent")
    for image_id, expected_hash in image_hashes.items():
        image_path = image_root / f"{image_id}.jpg"
        if not image_path.is_file() or sha256_file(image_path) != expected_hash:
            raise ValueError(f"Holdout image is missing or changed: {image_id}.jpg")
    return {
        "question_count": len(question_ids),
        "image_count": len(image_hashes),
        "questions_sha256": questions_hash,
        "subset_manifest_sha256": sha256_file(manifest_path),
        "question_ids_sha256": question_ids_digest(question_ids),
    }


def bind_protocol_data(protocol_path: Path, root: Path) -> Dict[str, Any]:
    """Bind data hashes exactly once, after the frozen sampling recipe is run."""
    protocol = _read_json(protocol_path)
    data = protocol["data"]
    if any(data.get(key) for key in (
        "questions_sha256", "subset_manifest_sha256", "question_ids_sha256"
    )):
        raise ValueError("Protocol data are already bound; create a new protocol instead")
    _validate_static(protocol, root)
    observed = _validate_subset(protocol, root)
    data.update(observed)
    protocol["status"] = "frozen"
    protocol["data_bound_at"] = datetime.now(timezone.utc).isoformat()
    _write_json(protocol_path, protocol)
    return observed


def validate_protocol(protocol_path: Path, root: Path) -> Dict[str, Any]:
    """Reject any code, model, development-set, or bound-data drift."""
    protocol = _read_json(protocol_path)
    if protocol.get("status") != "frozen":
        raise ValueError("Protocol data must be bound before evaluation")
    _validate_static(protocol, root)
    observed = _validate_subset(protocol, root)
    for key, value in observed.items():
        if key in protocol["data"] and protocol["data"][key] != value:
            raise ValueError(f"Bound data hash mismatch for {key}")
    return {
        "protocol": protocol,
        "data_path": _workspace_path(root, protocol["data"]["questions"]),
        "image_root": _workspace_path(root, protocol["data"]["directory"]) / "images",
        "output_root": _workspace_path(root, protocol["execution"]["output_root"]),
        "observed": observed,
    }
