#!/usr/bin/env python3
"""Prepare a small official GQA validation subset without downloading full ZIPs.

The Stanford archives support HTTP byte ranges. A seekable remote reader lets
``zipfile`` fetch only the central directories, validation questions, and images
required by the deterministic subset.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import random
import subprocess
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping

QUESTIONS_URL = "https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip"
IMAGES_URL = "https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip"


class HTTPRangeReader(io.RawIOBase):
    """Minimal read/seek interface over a range-capable HTTP resource."""

    def __init__(self, url: str, *, timeout: float = 60.0):
        self.url = url
        self.timeout = timeout
        self._position = 0
        self._size = self._remote_size()

    def _remote_size(self) -> int:
        request = urllib.request.Request(self.url, method="HEAD")
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            size = response.headers.get("Content-Length")
        if size is None:
            raise RuntimeError(f"Remote archive has no Content-Length: {self.url}")
        return int(size)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self._position + offset
        elif whence == io.SEEK_END:
            position = self._size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if position < 0:
            raise ValueError("Cannot seek before the remote archive")
        self._position = position
        return position

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self._size - self._position
        if size == 0 or self._position >= self._size:
            return b""
        end = min(self._size - 1, self._position + size - 1)
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self._position}-{end}"}
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            if response.status != 206:
                raise RuntimeError(f"Server ignored HTTP Range for {self.url}")
            payload = response.read()
        expected = end - self._position + 1
        if len(payload) != expected:
            raise RuntimeError(
                f"Short range response for {self.url}: {len(payload)} != {expected}"
            )
        self._position += len(payload)
        return payload


class CurlHTTPRangeReader(HTTPRangeReader):
    """Range reader for environments where Python TLS cannot reach Stanford."""

    def __init__(
        self,
        url: str,
        *,
        timeout: float = 60.0,
        cache_dir: Path | None = None,
    ):
        self.cache_dir = cache_dir
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        super().__init__(url, timeout=timeout)

    def _cache_path(self, start: int, end: int) -> Path | None:
        if self.cache_dir is None:
            return None
        key = hashlib.sha256(f"{self.url}\n{start}-{end}".encode()).hexdigest()
        return self.cache_dir / f"{key}.bin"

    def _curl(self, *args: str) -> bytes:
        command = [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--retry",
            "3",
            "--retry-all-errors",
            "--retry-delay",
            "2",
            "--max-time",
            str(self.timeout),
            *args,
        ]
        return subprocess.run(command, check=True, capture_output=True).stdout

    def _remote_size(self) -> int:
        payload = self._curl("--head", self.url).decode("iso-8859-1")
        sizes = [
            int(line.split(":", 1)[1].strip())
            for line in payload.splitlines()
            if line.lower().startswith("content-length:")
        ]
        if not sizes:
            raise RuntimeError(f"Remote archive has no Content-Length: {self.url}")
        return sizes[-1]

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self._size - self._position
        if size > 1024 * 1024:
            chunks = []
            remaining = size
            while remaining:
                chunk = self.read(min(remaining, 1024 * 1024))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            return b"".join(chunks)
        if size == 0 or self._position >= self._size:
            return b""
        end = min(self._size - 1, self._position + size - 1)
        expected = end - self._position + 1
        cache_path = self._cache_path(self._position, end)
        if cache_path is not None and cache_path.is_file():
            payload = cache_path.read_bytes()
        else:
            payload = self._curl(
                "--range",
                f"{self._position}-{end}",
                "--max-filesize",
                str(expected),
                self.url,
            )
            if cache_path is not None:
                cache_path.write_bytes(payload)
        if len(payload) != expected:
            raise RuntimeError(
                f"Short range response for {self.url}: {len(payload)} != {expected}"
            )
        self._position += len(payload)
        return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_member(archive: zipfile.ZipFile, suffix: str) -> str:
    matches = [name for name in archive.namelist() if name.endswith(suffix)]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one ZIP member ending in {suffix!r}, got {matches}")
    return matches[0]


def _ids_digest(question_ids: Any) -> str:
    payload = json.dumps(
        sorted(str(question_id) for question_id in question_ids),
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_excluded_ids(manifest_paths: Any) -> set[str]:
    excluded = set()
    for manifest_path in manifest_paths:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        question_ids = manifest.get("question_ids")
        if not isinstance(question_ids, list) or not question_ids:
            raise ValueError(f"Excluded subset has no question_ids: {manifest_path}")
        excluded.update(str(question_id) for question_id in question_ids)
    return excluded


def _select_questions(
    payload: Mapping[str, Any],
    max_samples: int,
    seed: int,
    excluded_ids: Any = (),
) -> Dict[str, Any]:
    excluded = {str(question_id) for question_id in excluded_ids}
    items = [item for item in payload.items() if str(item[0]) not in excluded]
    if max_samples < 1 or max_samples > len(items):
        raise ValueError(f"max_samples must be in [1, {len(items)}] after exclusions")
    indices = random.Random(seed).sample(range(len(items)), max_samples)
    return dict(items[index] for index in sorted(indices))


def prepare_subset(
    output: Path,
    max_samples: int,
    seed: int,
    exclude_manifests: Any = (),
    http_backend: str = "urllib",
    http_timeout: float = 60.0,
    image_workers: int = 1,
) -> Dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    image_root = output / "images"
    image_root.mkdir(exist_ok=True)
    excluded_ids = _load_excluded_ids(exclude_manifests)
    readers = {"urllib": HTTPRangeReader, "curl": CurlHTTPRangeReader}
    if http_backend not in readers:
        raise ValueError(f"Unsupported HTTP backend: {http_backend}")
    if http_timeout <= 0:
        raise ValueError("http_timeout must be positive")
    if image_workers < 1:
        raise ValueError("image_workers must be positive")
    reader = readers[http_backend]

    def open_reader(url: str) -> HTTPRangeReader:
        if http_backend == "curl":
            return reader(
                url,
                timeout=http_timeout,
                cache_dir=output / ".range_cache",
            )
        return reader(url, timeout=http_timeout)

    with zipfile.ZipFile(open_reader(QUESTIONS_URL)) as archive:
        member = _find_member(archive, "val_balanced_questions.json")
        all_questions = json.loads(archive.read(member))
    if not isinstance(all_questions, dict):
        raise RuntimeError("Official validation questions must be a JSON object")
    selected = _select_questions(all_questions, max_samples, seed, excluded_ids)

    questions_path = output / "questions.json"
    questions_path.write_text(
        json.dumps(selected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    image_ids = sorted({str(record["imageId"]) for record in selected.values()})
    with zipfile.ZipFile(open_reader(IMAGES_URL)) as archive:
        names = set(archive.namelist())
        members = {
            image_id: _find_member(archive, f"/{image_id}.jpg")
            for image_id in image_ids
        }
        for member in members.values():
            if member not in names:
                raise RuntimeError(f"Image member disappeared from archive: {member}")

        def fetch_image(image_id: str) -> tuple[str, bool]:
            destination = image_root / f"{image_id}.jpg"
            if destination.is_file() and destination.stat().st_size > 0:
                return image_id, False
            if image_workers == 1:
                payload = archive.read(members[image_id])
            else:
                worker_archive = copy.copy(archive)
                worker_archive.fp = open_reader(IMAGES_URL)
                payload = worker_archive.read(members[image_id])
            destination.write_bytes(payload)
            return image_id, True

        with ThreadPoolExecutor(max_workers=image_workers) as pool:
            results = pool.map(fetch_image, image_ids)
            for index, (image_id, downloaded) in enumerate(results, start=1):
                status = "downloaded" if downloaded else "cached"
                print(f"[{index}/{len(image_ids)}] {image_id}.jpg ({status})", flush=True)

    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "questions_url": QUESTIONS_URL,
            "questions_member": "val_balanced_questions.json",
            "images_url": IMAGES_URL,
            "http_range_backend": http_backend,
        },
        "split": "val_balanced",
        "selection": {
            "seed": seed,
            "max_samples": max_samples,
            "excluded_question_ids": sorted(excluded_ids),
            "excluded_question_ids_sha256": _ids_digest(excluded_ids),
        },
        "question_count": len(selected),
        "image_count": len(image_ids),
        "question_ids": list(selected),
        "image_ids": image_ids,
        "questions_sha256": _sha256(questions_path),
        "images_sha256": {
            image_id: _sha256(image_root / f"{image_id}.jpg")
            for image_id in image_ids
        },
    }
    manifest_path = output / "subset_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--http-backend", choices=("urllib", "curl"), default="urllib")
    parser.add_argument("--http-timeout", type=float, default=60.0)
    parser.add_argument("--image-workers", type=int, default=1)
    parser.add_argument(
        "--exclude-manifest",
        type=Path,
        action="append",
        default=[],
        help="Development subset manifest whose question IDs must be excluded",
    )
    args = parser.parse_args()
    manifest = prepare_subset(
        args.output.resolve(),
        args.max_samples,
        args.seed,
        args.exclude_manifest,
        http_backend=args.http_backend,
        http_timeout=args.http_timeout,
        image_workers=args.image_workers,
    )
    print(
        f"Prepared {manifest['question_count']} questions and "
        f"{manifest['image_count']} images in {args.output.resolve()}"
    )


if __name__ == "__main__":
    main()
