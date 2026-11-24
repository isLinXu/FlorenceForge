#!/usr/bin/env python3
"""Run the frozen E10 evaluation on synthetic rows without loading a model."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from florence_forge.evaluation.gqa_e10_evaluation import (
    build_diagnostic_payload,
    evaluate_e10_predictions,
    write_e10_evaluation,
)

ROOT = Path(__file__).resolve().parents[1]
STRATA = ("attribute_query", "relation", "object_existence")


def synthetic_rows(config: dict[str, Any], rescue_count: int) -> list[dict[str, Any]]:
    rows = []
    unit_index = 0
    for question_index in range(config["cohort"]["question_count"]):
        question_id = f"fake_q_{question_index:03d}"
        image_id = f"fake_image_{question_index:03d}"
        stratum = STRATA[question_index % len(STRATA)]
        for strategy in config["source_trajectories"]["strategies"]:
            rescue = unit_index < rescue_count
            unit_index += 1
            common = {
                "question_id": question_id,
                "image_id": image_id,
                "strategy": strategy,
                "semantic_stratum": stratum,
                "original_gold": "yes",
                "r1_gold": "no",
                "r2_gold": "no",
                "error": None,
            }

            def add(condition: str, prediction: str, repeat: int = 0) -> None:
                rows.append(common | {
                    "condition": condition,
                    "repeat": repeat,
                    "prediction": prediction,
                })

            for repeat in range(3):
                add("I0", "yes", repeat)
            add("I1", "yes" if rescue else "no")
            add("I2", "no" if rescue else "yes")
            add("I3", "yes")
            add("D", "unknown")
            add("R1", "no")
            add("U", "yes")
            add("R2", "no")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/gqa_e10_minimal_v1.json")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/gqa_e10_offline_validation")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = args.output
    output.mkdir(parents=True, exist_ok=True)

    go_rows = synthetic_rows(config, rescue_count=12)
    predictions_path = output / "synthetic_predictions.jsonl"
    predictions_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in go_rows),
        encoding="utf-8",
    )
    diagnostic = build_diagnostic_payload(go_rows)
    diagnostic_path = output / "diagnostic_payload.json"
    diagnostic_path.write_text(json.dumps(diagnostic, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if "r2_gold" in diagnostic_path.read_text(encoding="utf-8"):
        raise AssertionError("R2 gold leaked into diagnostic payload")

    go = evaluate_e10_predictions(go_rows, config, audit_passed=True)
    confirmed = set(go["field_only_rescues"])
    go = evaluate_e10_predictions(
        go_rows, config, audit_passed=True, human_confirmed_rescues=confirmed
    )
    if go["decision"] != "conditional_go":
        raise AssertionError(f"Synthetic positive control failed: {go['gate_checks']}")
    write_e10_evaluation(go, output / "positive_control")

    no_go_rows = synthetic_rows(config, rescue_count=0)
    no_go = evaluate_e10_predictions(no_go_rows, config, audit_passed=True)
    if no_go["decision"] != "no_go" or no_go["primary_delta"] != 0.0:
        raise AssertionError("Synthetic negative control did not produce the expected No-Go")
    write_e10_evaluation(no_go, output / "negative_control")

    summary = {
        "schema_version": 1,
        "scope": "synthetic_model_free_validation_only",
        "model_loaded": False,
        "candidate_trajectories_generated": False,
        "real_gqa_predictions_used": False,
        "config": str(args.config),
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "synthetic_predictions_sha256": hashlib.sha256(predictions_path.read_bytes()).hexdigest(),
        "synthetic_unit_count": go["sample_count"],
        "synthetic_question_count": go["question_count"],
        "positive_control": {
            "decision": go["decision"],
            "primary_delta_percentage_points": go["primary_delta_percentage_points"],
            "primary_delta_ci": go["primary_delta_ci"],
            "rescue_count": len(go["field_only_rescues"]),
        },
        "negative_control": {
            "decision": no_go["decision"],
            "primary_delta_percentage_points": no_go["primary_delta_percentage_points"],
        },
    }
    (output / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
