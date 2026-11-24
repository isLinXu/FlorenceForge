#!/usr/bin/env python3
"""Compare same-named GQA arms across fault or evidence conditions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from florence_forge.evaluation.gqa_conditions import compare_condition_shards


def _condition(value: str) -> tuple[str, Path]:
    label, separator, shard = value.partition("=")
    if not separator or not label or not shard:
        raise argparse.ArgumentTypeError("Condition must have the form LABEL=SHARD_DIRECTORY")
    return label, Path(shard)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--condition",
        action="append",
        type=_condition,
        required=True,
        metavar="LABEL=SHARD",
        help="Named single-arm shard; repeat for every paired condition",
    )
    args = parser.parse_args()
    result = compare_condition_shards(args.condition, args.output)
    for mode, values in result["comparison"]["modes"].items():
        print(f"{mode}: EM={values['exact_match']:.4f}, n={values['sample_count']}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
