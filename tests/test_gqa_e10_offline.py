"""Model-free prerequisite tests for the frozen GQA E10 protocol."""

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

import florence_forge.evaluation.gqa_e10_evaluation as evaluation_module
from florence_forge.evaluation.gqa_e10_evaluation import (
    build_diagnostic_payload,
    evaluate_e10_predictions,
    label_agreement,
)
from florence_forge.evaluation.gqa_e10_semantics import (
    apply_field_intervention,
    compute_counterfactual_answers,
    execute_structured_program,
    mislocalized_crop_box,
    random_crop_box,
    validate_counterfactual_label,
    validate_crop_box,
    validate_observation_provenance,
)
ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/gqa_e10_minimal_v1.json").read_text())
STRATA = ("attribute_query", "relation", "object_existence")


def synthetic_rows(config, rescue_count):
    """Keep test fixtures independent of the repository's optional scripts package."""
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

            def add(condition, prediction, repeat=0):
                rows.append(common | {
                    "condition": condition, "repeat": repeat, "prediction": prediction,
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


def _state():
    return {
        "objects": {
            "1": {
                "name": "cat",
                "attributes": {"color": "red"},
                "relations": [{"object": "2", "name": "on"}],
            },
            "2": {
                "name": "rug",
                "attributes": {"color": "black"},
                "relations": [],
            },
        }
    }


def _query_question():
    return {
        "imageId": "img",
        "semantic": [
            {"operation": "select", "dependencies": [], "argument": "cat (1)"},
            {"operation": "query", "dependencies": [0], "argument": "color"},
        ],
        "answer": "red",
        "fullAnswer": "The cat is red.",
    }


def _one_unit():
    return synthetic_rows(CONFIG, rescue_count=0)[:10]


def _fast_config():
    config = copy.deepcopy(CONFIG)
    config["statistics"]["bootstrap_samples"] = 50
    return config


def test_executor_separates_answers_negation_and_missing_evidence():
    state = _state()
    assert execute_structured_program(state, _query_question()["semantic"])["answer"] == "red"
    relation_program = [
        {"operation": "select", "dependencies": [], "argument": "rug (2)"},
        {"operation": "relate", "dependencies": [0], "argument": "cat,on,s (1)"},
        {"operation": "exist", "dependencies": [1], "argument": "?"},
    ]
    assert execute_structured_program(state, relation_program)["answer"] == "yes"
    state["objects"]["1"]["relations"] = []
    assert execute_structured_program(state, relation_program)["answer"] == "no"
    del state["objects"]["1"]["attributes"]["color"]
    assert execute_structured_program(state, _query_question()["semantic"])["answer"] == "unknown"
    with pytest.raises(ValueError, match="Unsupported E10 operation"):
        execute_structured_program(state, [{"operation": "choose", "dependencies": [], "argument": "x"}])


def test_answer_toxicity_is_byte_invariant_and_three_labels_are_checked():
    changed = _state()
    changed["objects"]["1"]["attributes"]["color"] = "blue"
    deleted = _state()
    del deleted["objects"]["1"]["attributes"]["color"]
    states = {"original": _state(), "changed": changed, "invariant": _state(), "deleted": deleted}
    baseline = compute_counterfactual_answers(_query_question(), states)
    poisoned = _query_question()
    poisoned.update({
        "answer": "TOXIC_GOLD_9F27",
        "fullAnswer": "TOXIC_GOLD_9F27",
        "question": "TOXIC_GOLD_9F27",
        "annotations": {"answer": "TOXIC_GOLD_9F27"},
    })
    assert compute_counterfactual_answers(poisoned, states) == baseline
    assert "TOXIC_GOLD_9F27" not in json.dumps(baseline)
    assert baseline == {"original": "red", "changed": "blue", "invariant": "red", "deleted": "unknown"}
    validate_counterfactual_label(baseline["original"], baseline["changed"], "answer-changed")
    validate_counterfactual_label(baseline["original"], baseline["invariant"], "answer-invariant")
    validate_counterfactual_label(baseline["original"], baseline["deleted"], "unanswerable_by_tool_evidence_only")
    with pytest.raises(ValueError, match="Invalid answer-changed"):
        validate_counterfactual_label("red", "red", "answer-changed")


def test_provenance_rejects_oracle_additions_hash_tampering_and_bad_parsers():
    raw = "color: red"
    observation = {
        "question_id": "q",
        "image_id": "img",
        "strategy": "fixed_retry",
        "source_trajectory_sha256": "a" * 64,
        "fields": [{
            "field_path": "/steps/0/attributes/color",
            "value": "red",
            "source_step_id": "0",
            "source_attempt": 1,
            "raw_output_sha256": hashlib.sha256(raw.encode()).hexdigest(),
            "raw_span_or_box": {"start": 7, "end": 10},
            "provenance_type": "verbatim",
        }],
    }
    validate_observation_provenance(observation, {"0": raw})
    oracle_added = copy.deepcopy(observation)
    oracle_added["fields"].append(copy.deepcopy(observation["fields"][0]) | {
        "field_path": "/oracle/color",
        "value": "blue",
        "raw_span_or_box": {"start": 7, "end": 10},
    })
    with pytest.raises(ValueError, match="does not match its raw span"):
        validate_observation_provenance(oracle_added, {"0": raw})
    tampered = copy.deepcopy(observation)
    tampered["fields"][0]["raw_output_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_observation_provenance(tampered, {"0": raw})
    parsed = copy.deepcopy(observation)
    parsed["fields"][0].update(provenance_type="deterministic_parse", parser_id="unapproved")
    with pytest.raises(ValueError, match="unapproved parser"):
        validate_observation_provenance(parsed, {"0": raw}, allowed_parsers={"caption_v1"})


def test_intervention_is_local_and_does_not_mutate_source():
    observation = _state()
    before = copy.deepcopy(observation)
    changed, paths = apply_field_intervention(
        observation, "/objects/1/attributes/color", "replace", value="blue"
    )
    assert observation == before
    assert changed["objects"]["1"]["attributes"]["color"] == "blue"
    assert paths == ["/objects/1/attributes/color"]
    with pytest.raises(ValueError, match="Undeclared intervention changes"):
        apply_field_intervention(
            observation, "/objects/1/attributes/color", "replace", value="blue",
            derived_updates={"/objects/2/attributes/color": "white"},
        )
    with_derived, derived_paths = apply_field_intervention(
        observation, "/objects/1/attributes/color", "replace", value="blue",
        derived_updates={"/objects/2/attributes/color": "white"},
        allowed_changed_paths={"/objects/2/attributes/color"},
    )
    assert with_derived["objects"]["2"]["attributes"]["color"] == "white"
    assert len(derived_paths) == 2
    deleted, _ = apply_field_intervention(observation, "/objects/1/attributes/color", "delete")
    assert "color" not in deleted["objects"]["1"]["attributes"]
    with pytest.raises(ValueError, match="List-item deletion"):
        apply_field_intervention(observation, "/objects/1/relations/0", "delete")


def test_crop_geometry_is_deterministic_bounded_and_target_aware():
    first = random_crop_box(200, 100, "q", seed=20261109)
    second = random_crop_box(200, 100, "q", seed=20261109)
    assert first == second
    validate_crop_box(first, 200, 100)
    target = [0, 0, 20, 20]
    crop = mislocalized_crop_box(200, 100, [target], [160, 40, 20, 20])
    validate_crop_box(crop, 200, 100, target_boxes=[target])
    with pytest.raises(ValueError, match="target IoU"):
        mislocalized_crop_box(200, 100, [[0, 0, 100, 100]], [40, 40, 20, 20])


def test_diagnostic_payload_excludes_r2_and_deletion():
    rows = _one_unit()
    payload = build_diagnostic_payload(rows)
    encoded = json.dumps(payload, sort_keys=True)
    assert "R2" not in encoded and "r2_gold" not in encoded
    assert set(payload[0]["conditions"]) == {"I0", "I1", "I2", "I3", "R1", "U"}
    changed_r2 = copy.deepcopy(rows)
    changed_r2[-1]["prediction"] = "definitely_different"
    assert build_diagnostic_payload(changed_r2) == payload


def test_deletion_does_not_change_primary_predictors_or_outcome():
    rows = _one_unit()
    baseline = evaluate_e10_predictions(rows, _fast_config(), audit_passed=True)
    changed = copy.deepcopy(rows)
    deletion = next(row for row in changed if row["condition"] == "D")
    deletion["prediction"] = "completely_different"
    result = evaluate_e10_predictions(changed, _fast_config(), audit_passed=True)
    assert result["units"][0]["predictions"] == baseline["units"][0]["predictions"]
    assert result["units"][0]["held_out_compliance"] == baseline["units"][0]["held_out_compliance"]
    assert result["primary_delta"] == baseline["primary_delta"]


def test_cluster_bootstrap_keeps_strategies_together_and_recomputes_delta():
    units = evaluation_module._evaluate_units(synthetic_rows(CONFIG, rescue_count=12))
    original_delta = evaluation_module._delta
    replicate_sizes = []

    def spy(replicate):
        replicate_sizes.append(len(replicate))
        by_image = {}
        for unit in replicate:
            by_image.setdefault(unit["image_id"], []).append(unit["strategy"])
        assert all(
            strategies.count("fixed_retry") == strategies.count("agentic_retry")
            for strategies in by_image.values()
        )
        return original_delta(replicate)

    with patch.object(evaluation_module, "_delta", side_effect=spy) as mocked:
        evaluation_module._cluster_bootstrap_delta(units, samples=8, seed=3, confidence_level=0.95)
    assert mocked.call_count == 8
    assert len(replicate_sizes) == 8


def test_errors_and_unstable_replays_remain_in_denominator():
    rows = _one_unit()
    for row in rows:
        if row["condition"] == "I0" and row["repeat"] == 2:
            row["prediction"] = "different"
        if row["condition"] == "R2":
            row["prediction"] = ""
            row["error"] = "synthetic execution failure"
    result = evaluate_e10_predictions(rows, _fast_config(), audit_passed=True)
    assert result["sample_count"] == 1
    assert result["unstable_question_strategy_rate"] == 1.0
    assert result["units"][0]["stable"] is False
    assert result["units"][0]["held_out_compliance"] is False
    assert result["gate_checks"]["replay_stable"] is False
    assert result["decision"] == "no_go"


def test_label_agreement_and_missing_conditions_fail_explicitly():
    agreement = label_agreement(["a", "a", "b", "b"], ["a", "b", "b", "b"])
    assert agreement["exact_agreement"] == 0.75
    assert agreement["cohens_kappa"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="complete frozen condition set"):
        evaluate_e10_predictions(_one_unit()[:-1], _fast_config(), audit_passed=True)


def test_positive_gate_requires_human_confirmation():
    rows = synthetic_rows(CONFIG, rescue_count=12)
    result = evaluate_e10_predictions(rows, _fast_config(), audit_passed=True)
    assert result["primary_delta"] >= CONFIG["gates"]["minimum_primary_accuracy_delta"]
    assert len(result["field_only_rescues"]) == 12
    assert result["decision"] == "no_go"
    confirmed = set(result["field_only_rescues"])
    confirmed_result = evaluate_e10_predictions(
        rows, _fast_config(), audit_passed=True, human_confirmed_rescues=confirmed
    )
    assert confirmed_result["decision"] == "conditional_go"
    assert set(confirmed_result["confirmed_rescues_per_strategy"].values()) == {6}


def test_synthetic_end_to_end_script_writes_positive_and_negative_controls(tmp_path):
    output = tmp_path / "offline"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/validate_gqa_e10_offline.py"), "--output", str(output)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads((output / "validation_summary.json").read_text())
    assert summary["model_loaded"] is False
    assert summary["candidate_trajectories_generated"] is False
    assert summary["positive_control"]["decision"] == "conditional_go"
    assert summary["negative_control"]["decision"] == "no_go"
    assert summary["synthetic_unit_count"] == 96
    assert (output / "positive_control/comparison.md").is_file()
    assert (output / "negative_control/comparison.json").is_file()
