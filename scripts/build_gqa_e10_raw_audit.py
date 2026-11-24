#!/usr/bin/env python3
"""Build raw-faithful observations and coverage reports without model calls."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from florence_forge.evaluation.gqa_comparison import load_gqa_prediction_records
from florence_forge.evaluation.gqa_e10_raw_evidence import (
    build_raw_coverage_dataset,
    write_raw_coverage_outputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    predictions = load_gqa_prediction_records(args.predictions)
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    if not isinstance(questions, dict):
        raise ValueError("Questions must be an object keyed by question ID")
    observations, coverage = build_raw_coverage_dataset(predictions, questions)
    write_raw_coverage_outputs(observations, coverage, args.output)
    manifest = {
        "schema_version": 1,
        "scope": "offline_raw_faithful_structured_view_and_coverage_audit",
        "model_calls": 0,
        "gold_answer_used": False,
        "scene_graph_used": False,
        "predictions": str(args.predictions),
        "predictions_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
        "questions": str(args.questions),
        "questions_sha256": hashlib.sha256(args.questions.read_bytes()).hexdigest(),
        "question_count": coverage["question_count"],
        "operation_count": coverage["operation_count"],
        "covered_operation_count": coverage["covered_operation_count"],
        "fully_covered_question_count": coverage["fully_covered_question_count"],
        "status_counts": coverage["status_counts"],
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
