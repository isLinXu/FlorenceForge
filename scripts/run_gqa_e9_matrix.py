#!/usr/bin/env python3
"""Run the R1 / E9 6-arm executable semantic state evaluation matrix (0 new visual calls)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from florence_forge.evaluation.gqa.e9_matrix import evaluate_e9_matrix, write_e9_report


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run R1 / E9 6-arm executable semantic state evaluation matrix."
    )
    parser.add_argument("--questions", required=True, help="GQA questions.json path")
    parser.add_argument("--e9a-predictions", required=True, help="Frozen E9-A (raw VQA) predictions.jsonl")
    parser.add_argument("--e9b-predictions", required=True, help="Frozen E9-B (Oracle prompted VQA) predictions.jsonl")
    parser.add_argument("--oracle-evidence", required=True, help="Frozen E6 Oracle evidence.jsonl")
    parser.add_argument("--raw-observations", required=True, help="Frozen raw tool observations.jsonl")
    parser.add_argument(
        "--unconsumed-audit-json",
        default=None,
        help="Optional E6 evidence_consumption_audit.json to track repairs on unconsumed-evidence errors",
    )
    parser.add_argument(
        "--oracle-closed-world",
        action="store_true",
        help="Opt into closed-world assumption on Oracle evidence (diagnostic upper bound only)",
    )
    parser.add_argument("--output-dir", required=True, help="Directory for e9_summary.json and e9_report.md")
    args = parser.parse_args()

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    e9a_preds = _load_jsonl(Path(args.e9a_predictions))
    e9b_preds = _load_jsonl(Path(args.e9b_predictions))
    oracle_ev = _load_jsonl(Path(args.oracle_evidence))
    raw_obs = _load_jsonl(Path(args.raw_observations))

    unconsumed_ids: list[str] | None = None
    if args.unconsumed_audit_json:
        audit_data = json.loads(Path(args.unconsumed_audit_json).read_text(encoding="utf-8"))
        cases = audit_data.get("cases") or audit_data.get("items") or []
        unconsumed_ids = [
            str(c["question_id"])
            for c in cases
            if isinstance(c, dict)
            and "unconsumed" in str(c.get("category") or c.get("mechanism") or c.get("bucket") or "").lower()
        ] or None

    report = evaluate_e9_matrix(
        questions=questions,
        e9a_predictions=e9a_preds,
        e9b_predictions=e9b_preds,
        oracle_evidences=oracle_ev,
        raw_observations=raw_obs,
        unconsumed_audit_ids=unconsumed_ids,
        oracle_closed_world=args.oracle_closed_world,
    )
    written = write_e9_report(report, args.output_dir)
    print(f"Wrote E9 JSON summary: {written['json']}")
    print(f"Wrote E9 Markdown report: {written['markdown']}")


if __name__ == "__main__":
    main()
