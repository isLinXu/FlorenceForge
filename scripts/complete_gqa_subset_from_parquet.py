#!/usr/bin/env python3
"""Complete a frozen official GQA subset from a QA-matched Parquet mirror.

Image IDs are recovered by matching each target image's complete official
``val_balanced`` QA set against a Parquet row. Row numbers and image paths are
never used as identifiers. QA-ambiguous images require a unique decoded-pixel
match to an official reference. All delivered images come from one mirror;
official references are used only for validation, never mixed into the output.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

MIRROR_URL = (
    "https://huggingface.co/datasets/vikhyatk/gqa-val/resolve/main/"
    "data/test-00000-of-00001.parquet"
)
QUESTIONS_URL = "https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip"
IMAGES_URL = "https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip"
QaKey = tuple[str, str, str]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ids_digest(question_ids: Iterable[str]) -> str:
    payload = json.dumps(sorted(question_ids), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _qa_key(record: Mapping[str, Any]) -> QaKey:
    try:
        return (
            str(record["question"]),
            str(record["answer"]),
            str(record["fullAnswer"]),
        )
    except KeyError as exc:
        raise ValueError(f"QA record lacks required field {exc.args[0]!r}") from exc


def _load_excluded_ids(paths: Iterable[Path]) -> tuple[set[str], dict[str, int]]:
    excluded: set[str] = set()
    counts: dict[str, int] = {}
    for path in paths:
        manifest = _load_json_object(path)
        question_ids = manifest.get("question_ids")
        if not isinstance(question_ids, list) or not question_ids:
            raise ValueError(f"Excluded subset has no question_ids: {path}")
        ids = {str(question_id) for question_id in question_ids}
        if len(ids) != len(question_ids):
            raise ValueError(f"Excluded subset has duplicate question IDs: {path}")
        counts[str(path)] = len(ids)
        excluded.update(ids)
    return excluded, counts


def _group_official_qa_by_image(
    official: Mapping[str, Any], image_ids: set[str]
) -> dict[str, frozenset[QaKey]]:
    grouped: dict[str, set[QaKey]] = defaultdict(set)
    for record in official.values():
        image_id = str(record["imageId"])
        if image_id in image_ids:
            grouped[image_id].add(_qa_key(record))
    missing = image_ids - grouped.keys()
    if missing:
        raise ValueError(f"Official questions lack {len(missing)} target images")
    return {image_id: frozenset(keys) for image_id, keys in grouped.items()}


def _match_images(
    parquet_path: Path,
    official_qa: Mapping[str, frozenset[QaKey]],
) -> tuple[dict[str, bytes], dict[str, int], int, dict[str, list[int]]]:
    """Match full official QA sets, separating unique and ambiguous images."""
    key_to_images: dict[QaKey, list[str]] = defaultdict(list)
    for image_id, keys in official_qa.items():
        for key in keys:
            key_to_images[key].append(image_id)

    matches: dict[str, tuple[int, bytes]] = {}
    ambiguous: dict[str, list[int]] = {}
    parquet_file = pq.ParquetFile(parquet_path)
    row_index = 0
    for batch in parquet_file.iter_batches(batch_size=100, columns=["image", "qa"]):
        for row in batch.to_pylist():
            row_keys = {_qa_key(qa) for qa in row["qa"]}
            hit_counts: Counter[str] = Counter()
            for key in row_keys:
                for image_id in key_to_images.get(key, ()):
                    hit_counts[image_id] += 1
            candidates = [
                image_id
                for image_id, keys in official_qa.items()
                if hit_counts[image_id] == len(keys)
            ]
            if len(candidates) > 1:
                raise ValueError(
                    f"Parquet row {row_index} ambiguously matches images {candidates}"
                )
            if candidates:
                image_id = candidates[0]
                image = row["image"]
                payload = image.get("bytes")
                if not isinstance(payload, bytes) or not payload:
                    raise ValueError(f"Parquet row {row_index} has no image bytes")
                if image_id in ambiguous:
                    ambiguous[image_id].append(row_index)
                elif image_id in matches:
                    previous_row, _ = matches.pop(image_id)
                    ambiguous[image_id] = [previous_row, row_index]
                else:
                    matches[image_id] = (row_index, payload)
            row_index += 1

    missing = set(official_qa) - matches.keys() - ambiguous.keys()
    if missing:
        examples = sorted(missing)[:10]
        raise ValueError(
            f"No Parquet match for {len(missing)} images; examples: {examples}"
        )
    return (
        {image_id: payload for image_id, (_, payload) in matches.items()},
        {image_id: row for image_id, (row, _) in matches.items()},
        row_index,
        ambiguous,
    )


def _pixel_metrics(reference: bytes, candidate: bytes) -> dict[str, Any]:
    left = np.asarray(Image.open(io.BytesIO(reference)).convert("RGB"), dtype=np.int16)
    right = np.asarray(Image.open(io.BytesIO(candidate)).convert("RGB"), dtype=np.int16)
    result: dict[str, Any] = {
        "reference_shape": list(left.shape),
        "candidate_shape": list(right.shape),
    }
    if left.shape != right.shape:
        result["mean_absolute_error"] = None
        return result
    difference = np.abs(left - right)
    result.update(
        mean_absolute_error=float(difference.mean()),
        max_absolute_error=int(difference.max()),
        decoded_pixels_identical=bool(np.array_equal(left, right)),
    )
    return result


def _disambiguate_with_official_images(
    parquet_path: Path,
    ambiguous_rows: Mapping[str, list[int]],
    image_root: Path,
    mirror_images: dict[str, bytes],
    parquet_rows: dict[str, int],
) -> dict[str, Any]:
    """Resolve QA ambiguity only when an official image gives a unique pixel match."""
    parquet_file = pq.ParquetFile(parquet_path)
    reports: dict[str, Any] = {}
    for image_id, rows in sorted(ambiguous_rows.items()):
        reference_path = image_root / f"{image_id}.jpg"
        if not reference_path.is_file():
            raise ValueError(f"QA-ambiguous image lacks official reference: {image_id}")
        reference = reference_path.read_bytes()
        candidates = []
        for row_index in rows:
            row = parquet_file.read_row_group(
                row_index // 100, columns=["image"]
            ).to_pylist()[row_index % 100]
            payload = row["image"]["bytes"]
            metrics = _pixel_metrics(reference, payload)
            candidates.append({"row": row_index, **metrics, "payload": payload})
        comparable = [
            candidate
            for candidate in candidates
            if candidate["mean_absolute_error"] is not None
        ]
        if not comparable:
            raise ValueError(f"No same-size mirror candidate for image {image_id}")
        best_score = min(candidate["mean_absolute_error"] for candidate in comparable)
        best = [
            candidate
            for candidate in comparable
            if candidate["mean_absolute_error"] == best_score
        ]
        if len(best) != 1:
            raise ValueError(f"Pixel matching is not unique for image {image_id}")
        selected = best[0]
        mirror_images[image_id] = selected["payload"]
        parquet_rows[image_id] = selected["row"]
        reports[image_id] = {
            "method": "unique minimum decoded RGB mean absolute error",
            "selected_row": selected["row"],
            "selected_mean_absolute_error": best_score,
            "candidates": [
                {key: value for key, value in candidate.items() if key != "payload"}
                for candidate in candidates
            ],
        }
    return reports


def _counter(values: Iterable[Any]) -> dict[str, int]:
    return dict(sorted(Counter(str(value) for value in values).items()))


def _stratification(questions: Mapping[str, Any]) -> dict[str, Any]:
    records = list(questions.values())
    steps = Counter(len(record["semantic"]) for record in records)
    depth = Counter(
        "1" if count == 1 else "2" if count == 2 else "3+"
        for count in (len(record["semantic"]) for record in records)
    )
    per_image = Counter(str(record["imageId"]) for record in records)
    return {
        "semantic_steps": _counter(steps.elements()),
        "semantic_step_groups": _counter(depth.elements()),
        "types_structural": _counter(
            record["types"]["structural"] for record in records
        ),
        "types_semantic": _counter(record["types"]["semantic"] for record in records),
        "types_detailed": _counter(record["types"]["detailed"] for record in records),
        "groups_global": _counter(
            record["groups"]["global"] or "none" for record in records
        ),
        "groups_local": _counter(
            record["groups"]["local"] or "none" for record in records
        ),
        "questions_per_image": _counter(per_image.values()),
        "images_with_multiple_questions": sum(
            count > 1 for count in per_image.values()
        ),
        "extra_questions_on_shared_images": sum(
            count - 1 for count in per_image.values()
        ),
    }


def complete_subset(
    subset: Path,
    official_questions_path: Path,
    parquet_path: Path,
    exclude_manifests: list[Path],
    seed: int,
    expected_parquet_sha256: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    questions_path = subset / "questions.json"
    questions = _load_json_object(questions_path)
    if not questions:
        raise ValueError("Subset has no questions")
    question_ids = [str(question_id) for question_id in questions]
    if len(set(question_ids)) != len(question_ids):
        raise ValueError("Subset question IDs are not unique")
    image_ids = sorted({str(record["imageId"]) for record in questions.values()})
    image_id_set = set(image_ids)

    official = _load_json_object(official_questions_path)
    for question_id, record in questions.items():
        if official.get(question_id) != record:
            raise ValueError(f"Selected question differs from official source: {question_id}")
    official_qa = _group_official_qa_by_image(official, image_id_set)

    parquet_sha256 = _sha256(parquet_path)
    if expected_parquet_sha256 and parquet_sha256 != expected_parquet_sha256:
        raise ValueError(
            f"Parquet SHA-256 mismatch: {parquet_sha256} != {expected_parquet_sha256}"
        )
    mirror_images, parquet_rows, parquet_row_count, ambiguous_rows = _match_images(
        parquet_path, official_qa
    )

    image_root = subset / "images"
    image_root.mkdir(exist_ok=True)
    manifest_path = subset / "subset_manifest.json"
    previous = _load_json_object(manifest_path) if manifest_path.is_file() else {}
    previous_completion = previous.get("image_completion", {})
    previous_official = previous_completion.get("official_reference_image_ids")
    if previous_official is not None:
        official_reference_ids = {str(image_id) for image_id in previous_official}
    else:
        official_reference_ids = {
            image_id
            for image_id in image_ids
            if (image_root / f"{image_id}.jpg").is_file()
        }
    if not official_reference_ids <= image_id_set:
        raise ValueError("Recorded official reference IDs are not in this subset")
    unique_qa_match_count = len(mirror_images)
    ambiguity_reports = _disambiguate_with_official_images(
        parquet_path, ambiguous_rows, image_root, mirror_images, parquet_rows
    )
    ambiguity_reports = previous_completion.get(
        "qa_ambiguity_resolutions", ambiguity_reports
    )
    if set(mirror_images) != image_id_set:
        raise ValueError("Not every target image has a unique mirror payload")

    previous_crosschecks = {
        entry["image_id"]: entry
        for entry in previous_completion.get("official_pixel_crosschecks", [])
    }
    crosschecks = []
    for image_id in sorted(official_reference_ids):
        path = image_root / f"{image_id}.jpg"
        reference = path.read_bytes()
        payload = mirror_images[image_id]
        if reference == payload and image_id in previous_crosschecks:
            entry = previous_crosschecks[image_id]
        else:
            entry = {
                "image_id": image_id,
                "official_bytes_identical": reference == payload,
                **_pixel_metrics(reference, payload),
            }
        crosschecks.append(entry)
    shape_mismatches = [
        entry["image_id"]
        for entry in crosschecks
        if entry["mean_absolute_error"] is None
    ]
    if shape_mismatches:
        raise ValueError(f"Official/mirror image shape mismatch: {shape_mismatches}")

    written = []
    for image_id in image_ids:
        destination = image_root / f"{image_id}.jpg"
        payload = mirror_images[image_id]
        if not destination.is_file() or destination.read_bytes() != payload:
            destination.write_bytes(payload)
            written.append(image_id)

    excluded, exclusion_counts = _load_excluded_ids(exclude_manifests)
    overlap = sorted(set(question_ids) & excluded)
    if overlap:
        raise ValueError(f"Subset overlaps excluded questions: {overlap}")

    images_sha256 = {
        image_id: _sha256(image_root / f"{image_id}.jpg") for image_id in image_ids
    }
    stratification = _stratification(questions)
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "questions_url": QUESTIONS_URL,
            "questions_member": "val_balanced_questions.json",
            "images_url": IMAGES_URL,
            "http_range_backend": "curl",
        },
        "split": "val_balanced",
        "selection": {
            "seed": seed,
            "max_samples": len(questions),
            "excluded_question_ids": sorted(excluded),
            "excluded_question_ids_sha256": _ids_digest(excluded),
        },
        "question_count": len(questions),
        "image_count": len(image_ids),
        "question_ids": question_ids,
        "image_ids": image_ids,
        "questions_sha256": _sha256(questions_path),
        "images_sha256": images_sha256,
        "image_completion": {
            "final_image_source": "mirror_only",
            "mirror_url": MIRROR_URL,
            "parquet_path": str(parquet_path),
            "parquet_sha256": parquet_sha256,
            "parquet_row_count": parquet_row_count,
            "official_questions_path": str(official_questions_path),
            "official_questions_sha256": _sha256(official_questions_path),
            "mapping_method": (
                "complete official val_balanced (question, answer, fullAnswer) "
                "sets matched to Parquet row QA; QA ambiguities require a unique "
                "official-reference decoded-pixel match"
            ),
            "parquet_rows": parquet_rows,
            "ambiguous_parquet_rows": ambiguous_rows,
            "qa_ambiguity_resolutions": ambiguity_reports,
            "official_reference_image_ids": sorted(official_reference_ids),
            "official_crosscheck_count": len(crosschecks),
            "official_pixel_crosschecks": crosschecks,
            "mirror_image_count": len(mirror_images),
            "images_written_or_replaced_this_run": len(written),
        },
        "stratification": stratification,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    audit = {
        "question_count": len(questions),
        "unique_question_id_count": len(set(question_ids)),
        "image_count": len(image_ids),
        "all_images_present": all(
            (image_root / f"{image_id}.jpg").is_file() for image_id in image_ids
        ),
        "all_image_hashes_match": all(
            images_sha256[image_id] == _sha256(image_root / f"{image_id}.jpg")
            for image_id in image_ids
        ),
        "exclusion_manifest_question_counts": exclusion_counts,
        "excluded_overlap_counts_by_manifest": {
            str(path): len(
                set(question_ids)
                & {
                    str(question_id)
                    for question_id in _load_json_object(path)["question_ids"]
                }
            )
            for path in exclude_manifests
        },
        "excluded_question_id_count": len(excluded),
        "excluded_overlap_count": len(overlap),
        "excluded_overlap_ids": overlap,
        "unique_qa_mirror_match_count": unique_qa_match_count,
        "pixel_resolved_mirror_match_count": len(ambiguous_rows),
        "unresolved_mirror_image_count": len(image_id_set - mirror_images.keys()),
        "final_image_source": "mirror_only",
        "mirror_image_count": len(mirror_images),
        "official_source_only_image_ids": [],
        "official_crosscheck_count": len(crosschecks),
        "official_byte_identical_count": sum(
            entry["official_bytes_identical"] for entry in crosschecks
        ),
        "official_pixel_shape_mismatch_count": len(shape_mismatches),
        "stratification": stratification,
        "subset_manifest_sha256": _sha256(manifest_path),
    }
    audit_path = subset / "subset_audit.json"
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--official-questions", type=Path, required=True)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--expected-parquet-sha256")
    parser.add_argument(
        "--exclude-manifest", type=Path, action="append", default=[], required=True
    )
    args = parser.parse_args()
    manifest, audit = complete_subset(
        args.subset.resolve(),
        args.official_questions.resolve(),
        args.parquet.resolve(),
        args.exclude_manifest,
        args.seed,
        args.expected_parquet_sha256,
    )
    print(
        f"Completed {manifest['question_count']} questions and "
        f"{manifest['image_count']} images; "
        f"official cross-checks={audit['official_crosscheck_count']}, "
        f"excluded overlap={audit['excluded_overlap_count']}"
    )


if __name__ == "__main__":
    main()
