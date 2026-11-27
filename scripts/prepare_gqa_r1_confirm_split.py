#!/usr/bin/env python3
"""Prepare and cryptographically freeze the independent GQA R1 confirmation split (N=256).

Strictly excludes ALL prior splits by BOTH ``question_id`` AND ``image_id``:
  - ``data/gqa/val_balanced_seed42_n32/subset_manifest.json``
  - ``data/gqa/val_balanced_holdout_seed20261027_n512/subset_manifest.json``
  - ``data/gqa/val_balanced_dev_seed20261028_n256/subset_manifest.json``

Uses 100% local cached official GQA data (``val_balanced_questions.json``,
``vikhyatk-gqa-val.parquet``, and ``val_all_scene_graphs.parquet``) and writes
both ``subset_manifest.json`` and the pre-registered frozen protocol
``configs/gqa_r1_confirm_v1.json`` BEFORE any confirmation model run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

FROZEN_CODE_FILES = (
    "florence_forge/evaluation/gqa/semantic_state.py",
    "florence_forge/evaluation/gqa/program_parser.py",
    "florence_forge/evaluation/gqa/program_baselines.py",
    "florence_forge/evaluation/gqa/oracle_evidence.py",
    "florence_forge/evaluation/gqa/e9_matrix.py",
    "scripts/run_gqa_e9_dev224_full_hybrid.py",
)

EXCLUDE_MANIFESTS = (
    "data/gqa/val_balanced_seed42_n32/subset_manifest.json",
    "data/gqa/val_balanced_holdout_seed20261027_n512/subset_manifest.json",
    "data/gqa/val_balanced_dev_seed20261028_n256/subset_manifest.json",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _qa_signature(qa_list: list[dict[str, Any]]) -> frozenset[tuple[str, str, str]]:
    return frozenset(
        (
            str(item.get("question") or "").strip(),
            str(item.get("answer") or "").strip(),
            str(item.get("fullAnswer") or "").strip(),
        )
        for item in qa_list
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--official-questions",
        type=Path,
        default=Path("data/gqa/_cache/val_balanced_questions.json"),
    )
    parser.add_argument(
        "--images-parquet",
        type=Path,
        default=Path("data/gqa/_cache/vikhyatk-gqa-val.parquet"),
    )
    parser.add_argument(
        "--scene-graphs-parquet",
        type=Path,
        default=Path("data/gqa/mirrors/alexwww94_gqa/val_all_scene_graphs.parquet"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/gqa/val_balanced_confirm_seed20261127_n256"),
    )
    parser.add_argument(
        "--protocol-output",
        type=Path,
        default=Path("configs/gqa_r1_confirm_v1.json"),
    )
    parser.add_argument("--sample-count", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()

    # 1. Collect strict dual exclusion sets (question_id AND image_id)
    excluded_qids: set[str] = set()
    excluded_img_ids: set[str] = set()
    exclude_hashes: dict[str, str] = {}
    for m_rel in EXCLUDE_MANIFESTS:
        m_path = Path(m_rel)
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        exclude_hashes[m_rel] = _sha256_file(m_path)
        excluded_qids.update(str(q) for q in m_data.get("question_ids", []))
        excluded_img_ids.update(str(i) for i in m_data.get("image_ids", []))

    print(f"Excluding {len(excluded_qids)} question_ids and {len(excluded_img_ids)} image_ids from 3 prior splits.")

    # 2. Load official val_balanced_questions.json and group by imageId
    all_questions: dict[str, dict[str, Any]] = json.loads(args.official_questions.read_text(encoding="utf-8"))
    sg_df = pd.read_parquet(args.scene_graphs_parquet, columns=["imageId"])
    valid_sg_images = set(sg_df["imageId"].astype(str).tolist())

    by_image: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for qid, q in all_questions.items():
        img_id = str(q["imageId"])
        by_image[img_id].append((str(qid), q))

    # Build unique QA-signature -> image_id index for eligible images
    sig_to_images: dict[frozenset[tuple[str, str, str]], list[str]] = defaultdict(list)
    for img_id, q_items in by_image.items():
        if img_id in excluded_img_ids or img_id not in valid_sg_images:
            continue
        if any(qid in excluded_qids for qid, _ in q_items):
            continue
        sig = _qa_signature([q for _, q in q_items])
        if sig:
            sig_to_images[sig].append(img_id)

    unique_sig_to_image = {sig: imgs[0] for sig, imgs in sig_to_images.items() if len(imgs) == 1}
    print(f"Eligible images with unique QA signature & scene graph: {len(unique_sig_to_image)}")

    # 3. Scan local image parquet to find available eligible images (deterministic order)
    pf = pq.ParquetFile(args.images_parquet)
    matched_image_ids: list[str] = []
    matched_row_indices: dict[str, int] = {}
    row_offset = 0
    for batch in pf.iter_batches(batch_size=512, columns=["qa"]):
        qa_col = batch.to_pydict()["qa"]
        for local_i, qa_list in enumerate(qa_col):
            sig = _qa_signature(qa_list or [])
            img_id = unique_sig_to_image.get(sig)
            if img_id is not None and img_id not in matched_row_indices:
                matched_row_indices[img_id] = row_offset + local_i
                matched_image_ids.append(img_id)
        row_offset += len(qa_col)

    matched_image_ids.sort()
    print(f"Matched eligible images in local parquet: {len(matched_image_ids)}")
    if len(matched_image_ids) < args.sample_count:
        raise RuntimeError(
            f"Insufficient eligible images ({len(matched_image_ids)} < {args.sample_count})"
        )

    # 4. Deterministic sampling: 1 question per unique image, N = sample_count
    rng = random.Random(args.seed)
    selected_images = sorted(rng.sample(matched_image_ids, args.sample_count))
    selected_questions: dict[str, dict[str, Any]] = {}
    selected_qids: list[str] = []
    struct_counts: Counter[str] = Counter()

    for img_id in selected_images:
        candidates = sorted(by_image[img_id], key=lambda item: item[0])
        qid, q_obj = rng.choice(candidates)
        assert qid not in excluded_qids and img_id not in excluded_img_ids
        selected_qids.append(qid)
        selected_questions[qid] = q_obj
        struct_counts[str((q_obj.get("types") or {}).get("structural") or "unknown")] += 1

    # 5. Extract only the selected 256 images from local parquet
    args.output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = args.output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    wanted_rows = {matched_row_indices[img_id]: img_id for img_id in selected_images}
    images_sha256: dict[str, str] = {}
    row_offset = 0
    for batch in pf.iter_batches(batch_size=256, columns=["image"]):
        img_col = batch.to_pydict()["image"]
        for local_i, img_struct in enumerate(img_col):
            global_idx = row_offset + local_i
            img_id = wanted_rows.get(global_idx)
            if img_id is not None:
                raw_bytes = img_struct["bytes"]
                out_img = images_dir / f"{img_id}.jpg"
                out_img.write_bytes(raw_bytes)
                images_sha256[img_id] = _sha256_bytes(raw_bytes)
        row_offset += len(img_col)

    assert len(images_sha256) == args.sample_count, (
        f"Expected {args.sample_count} images, extracted {len(images_sha256)}"
    )

    questions_path = args.output_dir / "questions.json"
    questions_path.write_text(
        json.dumps(selected_questions, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    questions_sha = _sha256_file(questions_path)

    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "role": "independent_confirmation_one_shot_frozen",
        "split": "val_balanced",
        "selection": {
            "seed": args.seed,
            "sample_count": args.sample_count,
            "group_by_image": True,
            "dual_exclusion_by_question_and_image": True,
            "excluded_manifests": exclude_hashes,
            "excluded_question_count": len(excluded_qids),
            "excluded_image_count": len(excluded_img_ids),
            "overlap_check_passed": True,
        },
        "question_count": len(selected_qids),
        "image_count": len(selected_images),
        "structural_distribution": dict(sorted(struct_counts.items())),
        "question_ids": selected_qids,
        "image_ids": selected_images,
        "questions_sha256": questions_sha,
        "images_sha256": images_sha256,
    }
    manifest_path = args.output_dir / "subset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # 6. Write cryptographically frozen pre-registered protocol JSON
    code_hashes = {rel: _sha256_file(Path(rel)) for rel in FROZEN_CODE_FILES}
    protocol = {
        "schema_version": 1,
        "protocol_id": "gqa_r1_confirm_v1",
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "status": "frozen_ready_for_one_shot_execution",
        "dataset": {
            "questions": str(questions_path),
            "questions_sha256": questions_sha,
            "manifest": str(manifest_path),
            "manifest_sha256": _sha256_file(manifest_path),
            "image_root": str(images_dir),
            "question_count": len(selected_qids),
            "image_count": len(selected_images),
            "zero_overlap_with": list(EXCLUDE_MANIFESTS),
        },
        "frozen_code_sha256": code_hashes,
        "execution": {
            "model": "models/paligemma-3b-mix-224",
            "backend_name": "paligemma",
            "device": "mps",
            "max_new_tokens": 16,
            "num_beams": 1,
            "seed": 42,
            "answer_interface": "question_type",
            "new_visual_calls_beyond_e9b": 0,
            "output_dir": "runs/gqa_r1_confirm_seed20261127_n256",
        },
        "preregistered_endpoints": {
            "primary_1": {
                "comparison": "E9-D_vs_E9-B",
                "minimum_delta_em_pp": 5.0,
                "require_ci_strictly_positive": True,
            },
            "primary_2": {
                "comparison": "E9-D_vs_VisProg+FB_and_ViperGPT+FB",
                "minimum_delta_em_pp": 0.0,
                "require_ci_strictly_positive": True,
            },
            "bootstrap_samples": 2000,
            "confidence_level": 0.95,
        },
    }
    args.protocol_output.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prepared independent confirmation split: {args.output_dir} ({len(selected_qids)} questions / {len(selected_images)} images)")
    print(f"Structural distribution: {dict(sorted(struct_counts.items()))}")
    print(f"Frozen protocol written to: {args.protocol_output}")


if __name__ == "__main__":
    main()
