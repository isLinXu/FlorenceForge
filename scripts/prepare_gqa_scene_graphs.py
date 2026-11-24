#!/usr/bin/env python3
"""Fetch and freeze only the official GQA scene graphs needed by a question set."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from prepare_gqa_subset import CurlHTTPRangeReader, HTTPRangeReader, _find_member, _sha256

SCENE_GRAPHS_URL = "https://downloads.cs.stanford.edu/nlp/data/gqa/sceneGraphs.zip"
SCENE_GRAPHS_MEMBER = "val_sceneGraphs.json"


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _fetch_range(start: int, end: int, cache: Path, timeout: float) -> bytes:
    expected = end - start + 1
    if cache.is_file() and cache.stat().st_size == expected:
        return cache.read_bytes()
    error = "not attempted"
    for _ in range(3):
        # A fresh process per attempt prevents curl retries from concatenating
        # partial stdout payloads. ZIP CRC and exact lengths are checked below.
        result = subprocess.run(
            [
                "curl", "--fail", "--silent", "--show-error", "--location",
                "--range", f"{start}-{end}", "--max-time", str(timeout),
                SCENE_GRAPHS_URL,
            ],
            capture_output=True,
        )
        payload = result.stdout
        if result.returncode == 0 and len(payload) == expected:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(payload)
            return payload
        error = (
            f"curl={result.returncode}, bytes={len(payload)}, "
            f"stderr={result.stderr.decode('utf-8', errors='replace').strip()}"
        )
    raise RuntimeError(f"Failed range {start}-{end}: {error}")


def _read_member_parallel(
    reader: HTTPRangeReader,
    info: zipfile.ZipInfo,
    cache_dir: Path,
    *,
    timeout: float,
    workers: int,
) -> bytes:
    reader.seek(info.header_offset)
    header = reader.read(30)
    if len(header) != 30 or header[:4] != b"PK\x03\x04":
        raise RuntimeError("Invalid local ZIP member header")
    fields = struct.unpack("<IHHHHHIIIHH", header)
    data_start = info.header_offset + 30 + fields[-2] + fields[-1]
    ranges = [
        (start, min(start + 1024 * 1024 - 1, data_start + info.compress_size - 1))
        for start in range(data_start, data_start + info.compress_size, 1024 * 1024)
    ]
    def fetch(item: tuple[int, int]) -> bytes:
        start, end = item
        return _fetch_range(
            start, end, cache_dir / f"{start}-{end}.bin", timeout
        )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        chunks = list(pool.map(fetch, ranges))
    compressed = b"".join(chunks)
    if len(compressed) != info.compress_size:
        raise RuntimeError("Compressed member length does not match ZIP metadata")
    if info.compress_type == zipfile.ZIP_DEFLATED:
        payload = zlib.decompress(compressed, wbits=-15)
    elif info.compress_type == zipfile.ZIP_STORED:
        payload = compressed
    else:
        raise RuntimeError(f"Unsupported ZIP compression: {info.compress_type}")
    if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
        raise RuntimeError("Scene graph member failed size or CRC validation")
    return payload


def prepare_scene_graphs(
    questions_path: Path,
    output: Path,
    *,
    http_backend: str = "curl",
    http_timeout: float = 60.0,
    download_workers: int = 8,
    scene_graphs_parquet: Path | None = None,
) -> dict[str, Any]:
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    if not isinstance(questions, dict) or not questions:
        raise ValueError("Questions must be a non-empty JSON object keyed by question ID")
    image_ids = []
    for question_id, record in questions.items():
        if not isinstance(record, Mapping) or not str(record.get("imageId") or "").strip():
            raise ValueError(f"Question {question_id!r} has no valid imageId")
        image_id = str(record["imageId"]).strip()
        if image_id not in image_ids:
            image_ids.append(image_id)
    image_ids.sort()

    output.mkdir(parents=True, exist_ok=True)
    if scene_graphs_parquet is not None:
        import pyarrow.parquet as pq

        table = pq.read_table(scene_graphs_parquet)
        required = {"imageId", "width", "height", "objects"}
        if not required.issubset(table.column_names):
            raise ValueError(f"Parquet mirror lacks columns: {sorted(required)}")
        source = {}
        for row in table.to_pylist():
            image_id = str(row["imageId"])
            if image_id in source:
                raise RuntimeError(f"Duplicate scene graph image ID: {image_id}")
            graph = {key: value for key, value in row.items() if key != "imageId"}
            graph["objects"] = json.loads(graph["objects"])
            source[image_id] = graph
        source_metadata = {
            "format": "parquet_mirror_of_official_val_scene_graphs",
            "upstream_url": SCENE_GRAPHS_URL,
            "mirror_url": (
                "https://huggingface.co/datasets/alexwww94/GQA/resolve/main/"
                "val_all_scene_graphs/val-00000-of-00001.parquet"
            ),
            "local_path": str(scene_graphs_parquet.resolve()),
            "sha256": _sha256(scene_graphs_parquet),
            "row_count": table.num_rows,
        }
    else:
        readers = {"urllib": HTTPRangeReader, "curl": CurlHTTPRangeReader}
        if http_backend not in readers:
            raise ValueError(f"Unsupported HTTP backend: {http_backend}")
        if http_timeout <= 0:
            raise ValueError("http_timeout must be positive")
        if download_workers < 1:
            raise ValueError("download_workers must be positive")
        reader_kwargs: dict[str, Any] = {"timeout": http_timeout}
        if http_backend == "curl":
            reader_kwargs["cache_dir"] = output / ".range_cache"
        reader = readers[http_backend](SCENE_GRAPHS_URL, **reader_kwargs)
        with zipfile.ZipFile(reader) as archive:
            member = _find_member(archive, SCENE_GRAPHS_MEMBER)
            info = archive.getinfo(member)
            if http_backend == "curl":
                payload = _read_member_parallel(
                    reader,
                    info,
                    output / ".member_cache" / member,
                    timeout=http_timeout,
                    workers=download_workers,
                )
            else:
                payload = archive.read(member)
            source = json.loads(payload)
        source_metadata = {
            "url": SCENE_GRAPHS_URL,
            "member": member,
            "member_crc32": f"{info.CRC:08x}",
            "member_compressed_size": info.compress_size,
            "member_uncompressed_size": info.file_size,
            "http_range_backend": http_backend,
        }
    if not isinstance(source, dict):
        raise RuntimeError("Official scene graphs must be a JSON object")
    missing = [image_id for image_id in image_ids if image_id not in source]
    if missing:
        raise RuntimeError(f"Official scene graphs are missing image IDs: {missing}")
    selected = {image_id: source[image_id] for image_id in image_ids}
    for image_id, graph in selected.items():
        if not isinstance(graph, dict) or not isinstance(graph.get("objects"), dict):
            raise RuntimeError(f"Scene graph {image_id} has no object mapping")

    output.mkdir(parents=True, exist_ok=True)
    graphs_path = output / "scene_graphs.json"
    graphs_path.write_text(
        json.dumps(selected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": source_metadata,
        "questions_path": str(questions_path.resolve()),
        "questions_sha256": _sha256(questions_path),
        "question_count": len(questions),
        "image_count": len(image_ids),
        "image_ids": image_ids,
        "missing_image_ids": [],
        "scene_graphs_sha256": _sha256(graphs_path),
        "per_image_sha256": {
            image_id: _canonical_hash(graph) for image_id, graph in selected.items()
        },
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Frozen questions.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--http-backend", choices=("urllib", "curl"), default="curl")
    parser.add_argument("--http-timeout", type=float, default=60.0)
    parser.add_argument(
        "--scene-graphs-parquet",
        type=Path,
        help="Local Parquet mirror preserving official image and object IDs",
    )
    args = parser.parse_args()
    manifest = prepare_scene_graphs(
        args.data.resolve(),
        args.output.resolve(),
        http_backend=args.http_backend,
        http_timeout=args.http_timeout,
        scene_graphs_parquet=args.scene_graphs_parquet,
    )
    print(
        f"Prepared {manifest['image_count']} scene graphs for "
        f"{manifest['question_count']} questions in {args.output.resolve()}"
    )


if __name__ == "__main__":
    main()
