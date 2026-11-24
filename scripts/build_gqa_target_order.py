#!/usr/bin/env python3
"""Build E8 target-order evidence by reordering frozen E6 facts only."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from florence_forge.evaluation.gqa_target_order import build_target_order_dataset


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Frozen E6 evidence.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.input.expanduser().resolve()
    records = [
        json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    candidates, manifest = build_target_order_dataset(records)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    evidence_path = output / "evidence.jsonl"
    evidence_path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
            for record in candidates
        ),
        encoding="utf-8",
    )
    manifest["inputs"] = {
        "base_evidence_path": str(source),
        "base_evidence_sha256": _sha256(source),
    }
    manifest["outputs"] = {
        "evidence_path": str(evidence_path),
        "evidence_sha256": _sha256(evidence_path),
    }
    (output / "target_order_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Built {len(candidates)} E8 records; "
        f"targeted={manifest['targeted_question_count']}, "
        f"text_changed={manifest['text_changed_question_count']}"
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
