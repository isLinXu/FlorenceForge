#!/usr/bin/env python3
"""Freeze a GQA holdout protocol, or bind its downloaded data exactly once."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from florence_forge.evaluation.gqa_protocol import (
    bind_protocol_data,
    create_protocol,
    validate_protocol,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument(
        "--exclude-manifest",
        type=Path,
        action="append",
        default=[],
        help="Development subset manifest; required when creating a protocol",
    )
    parser.add_argument("--sample-count", type=int, default=512)
    parser.add_argument("--selection-seed", type=int, default=20261027)
    parser.add_argument("--bind-data", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.bind_data and args.verify:
        parser.error("--bind-data and --verify are mutually exclusive")

    root = Path(__file__).resolve().parents[1]
    protocol_path = args.protocol.expanduser().resolve()
    if args.bind_data:
        result = bind_protocol_data(protocol_path, root)
    elif args.verify:
        result = validate_protocol(protocol_path, root)["observed"]
    else:
        if protocol_path.exists():
            raise ValueError(f"Refusing to overwrite an existing protocol: {protocol_path}")
        if not args.exclude_manifest:
            parser.error("creating a protocol requires at least one --exclude-manifest")
        protocol = create_protocol(
            root,
            [path.expanduser().resolve() for path in args.exclude_manifest],
            sample_count=args.sample_count,
            selection_seed=args.selection_seed,
        )
        protocol_path.parent.mkdir(parents=True, exist_ok=True)
        protocol_path.write_text(
            json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        result = {
            "protocol": str(protocol_path),
            "status": protocol["status"],
            "excluded_questions": len(protocol["data"]["excluded_question_ids"]),
            "model_files_hashed": len(protocol["model"]["files_sha256"]),
            "code_files_hashed": len(protocol["code_files_sha256"]),
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise SystemExit(f"error: {exc}") from exc
