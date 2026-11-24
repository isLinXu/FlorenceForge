#!/usr/bin/env python3
"""Build per-question and aggregate cost ledgers from GQA shards."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from florence_forge.evaluation.gqa_cost import build_gqa_cost_ledger


def _condition(value: str) -> tuple[str, Path]:
    label, separator, shard = value.partition("=")
    if not separator or not label or not shard:
        raise argparse.ArgumentTypeError("Condition must have the form LABEL=SHARD_DIRECTORY")
    return label, Path(shard)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--condition", action="append", type=_condition, required=True, metavar="LABEL=SHARD")
    args = parser.parse_args()
    result = build_gqa_cost_ledger(args.condition, args.output)
    for row in result["ledger"]["conditions"]:
        print(
            f"{row['condition']}: actual forwards={row['actual_model_forward_calls_total']}, "
            f"beam-call units={row['beam_call_units_total']}, "
            f"token coverage={row['generated_tokens_coverage']}"
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
