"""Offline tests for raw-faithful E10 observation and coverage adapters."""

import copy
import json
from pathlib import Path

from florence_forge.evaluation.gqa_comparison import load_gqa_prediction_records
from florence_forge.evaluation.gqa_e10_raw_evidence import (
    audit_program_coverage,
    build_raw_coverage_dataset,
    build_raw_faithful_observation,
)
from florence_forge.evaluation.gqa_e10_semantics import validate_observation_provenance

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "runs/gqa_diagnostic_dev_v1_smoke_n32/e6_oracle/shards/fixed_retry/predictions.jsonl"
QUESTIONS = ROOT / "data/gqa/val_balanced_dev_seed20261028_n256/smoke_seed42_n32/questions.json"


def _prediction(raw):
    return {
        "question_id": "q",
        "image_id": "img",
        "comparison_mode": "fixed_pipeline:retry",
        "error": None,
        "result": {
            "steps": [{
                "sub_task_index": 0,
                "intent": "describe",
                "attempts": 1,
                "tool_call": {"task_name": "DETAILED_CAPTION"},
                "raw_output": raw,
            }]
        },
    }


def _color_question():
    return {
        "semantic": [
            {"operation": "select", "dependencies": [], "argument": "sky (1)"},
            {"operation": "query", "dependencies": [0], "argument": "color"},
        ],
        "answer": "blue",
        "fullAnswer": "The sky is blue.",
    }


def test_typed_color_is_raw_grounded_and_answer_annotations_are_ignored():
    question = _color_question()
    baseline = build_raw_faithful_observation(_prediction("The sky is hazy and gray."), question)
    attributes = [field["value"] for field in baseline["fields"] if "/attributes/" in field["field_path"]]
    assert attributes == [{"object": "sky", "attribute": "color", "value": "gray"}]
    audit = audit_program_coverage(baseline, question["semantic"])
    assert audit["fully_covered"] is True
    assert audit["covered_operation_count"] == 2
    poisoned = copy.deepcopy(question)
    poisoned.update(answer="TOXIC_GOLD", fullAnswer="TOXIC_GOLD", question="TOXIC_GOLD")
    mutated = build_raw_faithful_observation(_prediction("The sky is hazy and gray."), poisoned)
    assert mutated == baseline
    assert "TOXIC_GOLD" not in json.dumps(mutated)


def test_exact_relation_and_detection_have_verifiable_provenance():
    question = {
        "semantic": [
            {"operation": "select", "dependencies": [], "argument": "rug (2)"},
            {"operation": "relate", "dependencies": [0], "argument": "cat,on,s (1)"},
            {"operation": "exist", "dependencies": [1], "argument": "?"},
        ]
    }
    observation = build_raw_faithful_observation(_prediction("We see a cat on the rug."), question)
    relations = [field["value"] for field in observation["fields"] if "/relations/" in field["field_path"]]
    assert relations == [{"source": "cat", "relation": "on", "target": "rug"}]
    assert audit_program_coverage(observation, question["semantic"])["fully_covered"] is True
    validate_observation_provenance(observation, observation["raw_outputs"], allowed_parsers={
        "caption_sentence_v1", "caption_exact_mention_v1", "caption_exact_relation_v1",
        "caption_typed_color_v1", "florence_loc_v1",
    })

    detection = {
        "question_id": "d",
        "image_id": "img2",
        "comparison_mode": "fixed_pipeline:retry",
        "error": None,
        "result": {"steps": [{
            "intent": "detect",
            "attempts": 1,
            "tool_call": {"task_name": "OD"},
            "raw_output": "<loc0000><loc0000><loc1022><loc1022> rug",
        }]},
    }
    detection_observation = build_raw_faithful_observation(detection, {
        "semantic": [{"operation": "select", "dependencies": [], "argument": "rug (2)"}]
    })
    values = {field["field_path"]: field["value"] for field in detection_observation["fields"]}
    assert values["/steps/0/detections/0/label"] == "rug"
    assert values["/steps/0/detections/0/bbox_xywh_normalized_1000"] == [0, 0, 998, 998]


def test_missing_negation_and_untyped_attributes_are_not_promoted_to_facts():
    missing_question = {
        "semantic": [
            {"operation": "select", "dependencies": [], "argument": "bench (1)"},
            {"operation": "exist", "dependencies": [0], "argument": "?"},
        ]
    }
    missing = build_raw_faithful_observation(_prediction("We see a cat."), missing_question)
    audit = audit_program_coverage(missing, missing_question["semantic"])
    assert [operation["status"] for operation in audit["operations"]] == ["missing", "dependency_missing"]
    assert audit["fully_covered"] is False

    negated_question = {
        "semantic": [
            {"operation": "select", "dependencies": [], "argument": "cat (1)"},
            {"operation": "filter color", "dependencies": [0], "argument": "not(red)"},
            {"operation": "exist", "dependencies": [1], "argument": "?"},
        ]
    }
    negated = build_raw_faithful_observation(_prediction("We see a black cat."), negated_question)
    statuses = [operation["status"] for operation in audit_program_coverage(negated, negated_question["semantic"])["operations"]]
    assert statuses == ["covered", "unsupported_negation", "dependency_missing"]

    untyped_question = {
        "semantic": [
            {"operation": "select", "dependencies": [], "argument": "object (1)"},
            {"operation": "query", "dependencies": [0], "argument": "material"},
        ]
    }
    untyped = build_raw_faithful_observation(_prediction("We see a wooden object."), untyped_question)
    statuses = [operation["status"] for operation in audit_program_coverage(untyped, untyped_question["semantic"])["operations"]]
    assert statuses == ["covered", "untyped_attribute"]


def test_source_error_keeps_empty_coverage_without_fabricating_evidence():
    prediction = {
        "question_id": "error",
        "image_id": "img",
        "comparison_mode": "fixed_pipeline:retry",
        "error": "timeout",
        "result": {"steps": []},
    }
    observation = build_raw_faithful_observation(prediction, _color_question())
    assert observation["fields"] == []
    audit = audit_program_coverage(observation, _color_question()["semantic"])
    assert audit["source_error"] == "timeout"
    assert audit["covered_operation_count"] == 0


def test_frozen_32_question_audit_has_complete_provenance_and_explicit_coverage():
    predictions = load_gqa_prediction_records(PREDICTIONS)
    questions = json.loads(QUESTIONS.read_text())
    observations, coverage = build_raw_coverage_dataset(predictions, questions)
    assert len(observations) == coverage["question_count"] == 32
    assert coverage["operation_count"] == 104
    assert 0 <= coverage["covered_operation_count"] <= 104
    assert coverage["fully_covered_question_count"] <= 32
    assert coverage["gold_answer_used"] is False
    assert coverage["scene_graph_used"] is False
    assert coverage["source_error_count"] == 1
    for observation in observations:
        validate_observation_provenance(observation, observation["raw_outputs"], allowed_parsers={
            "florence_loc_v1", "caption_sentence_v1", "caption_exact_mention_v1",
            "caption_typed_color_v1", "caption_exact_relation_v1",
        })
    by_id = {row["question_id"]: row for row in coverage["per_question"]}
    assert by_id["05935850"]["fully_covered"] is True
    assert by_id["09993428"]["covered_operation_count"] == 0
