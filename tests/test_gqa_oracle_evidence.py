import copy
import json
from pathlib import Path

import pytest

from florence_forge.evaluation.gqa_oracle_evidence import (
    build_oracle_evidence,
    build_oracle_evidence_dataset,
)

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data/gqa/val_balanced_dev_seed20261028_n256/smoke_seed42_n32"


def _graph():
    return {
        "img": {
            "width": 200,
            "height": 100,
            "objects": {
                "1": {
                    "name": "rug", "attributes": ["black"],
                    "x": 0, "y": 50, "w": 100, "h": 50,
                    "relations": [],
                },
                "2": {
                    "name": "cat", "attributes": ["tan"],
                    "x": 10, "y": 40, "w": 20, "h": 20,
                    "relations": [{"object": "1", "name": "on"}],
                },
                "3": {
                    "name": "cat", "attributes": ["white"],
                    "x": 150, "y": 10, "w": 20, "h": 20,
                    "relations": [{"object": "1", "name": "near"}],
                },
            },
        }
    }


def _question():
    return {
        "imageId": "img",
        "semantic": [
            {"operation": "select", "dependencies": [], "argument": "rug (1)"},
            {"operation": "filter color", "dependencies": [0], "argument": "red"},
            {"operation": "relate", "dependencies": [1], "argument": "cat,on,s (2)"},
            {"operation": "exist", "dependencies": [2], "argument": "?"},
        ],
        "answer": "yes",
        "fullAnswer": "Yes, a cat is on the rug.",
    }


def test_answer_and_annotation_mutation_is_byte_invariant():
    baseline = build_oracle_evidence("q", _question(), _graph())
    poisoned = _question()
    poisoned.update({
        "answer": "TOXIC_GOLD_9F27",
        "fullAnswer": "TOXIC_GOLD_9F27",
        "question": "TOXIC_GOLD_9F27",
        "entailed": ["TOXIC_GOLD_9F27"],
        "equivalent": ["TOXIC_GOLD_9F27"],
        "annotations": {"answer": {"0": "TOXIC_GOLD_9F27"}},
    })
    mutated = build_oracle_evidence("q", poisoned, _graph())
    assert json.dumps(mutated, sort_keys=True) == json.dumps(baseline, sort_keys=True)
    assert "TOXIC_GOLD_9F27" not in json.dumps(mutated)


def test_explicit_ids_and_real_edge_survive_empty_attribute_filter():
    evidence = build_oracle_evidence("q", _question(), _graph())
    assert evidence["operations"][0]["object_ids"] == ["1"]
    assert evidence["operations"][1]["object_ids"] == []
    assert evidence["operations"][1]["status"] == "mapped"
    assert evidence["operations"][2]["reference_object_ids"] == ["1"]
    assert evidence["operations"][2]["object_ids"] == ["2"]
    assert evidence["edges"] == [{
        "source": "2", "source_name": "cat", "relation": "on",
        "target": "1", "target_name": "rug",
    }]
    assert "Relation: cat (2) --on--> rug (1)." in evidence["evidence_text"]


def test_missing_explicit_id_is_unresolved_without_fallback():
    question = {
        "imageId": "img",
        "semantic": [
            {"operation": "select", "dependencies": [], "argument": "rug (999)"},
            {"operation": "exist", "dependencies": [0], "argument": "?"},
        ],
    }
    evidence = build_oracle_evidence("q", question, _graph())
    assert [op["status"] for op in evidence["operations"]] == ["unresolved", "unresolved"]
    assert evidence["operations"][0]["reason"] == "explicit_object_id_missing"
    assert evidence["nodes"] == []
    assert evidence["edges"] == []


def test_relation_must_be_a_real_directed_edge():
    question = {
        "imageId": "img",
        "semantic": [
            {"operation": "select", "dependencies": [], "argument": "rug (1)"},
            {"operation": "relate", "dependencies": [0], "argument": "cat,under,s (2)"},
        ],
    }
    evidence = build_oracle_evidence("q", question, _graph())
    assert evidence["operations"][1]["status"] == "mapped"
    assert evidence["operations"][1]["object_ids"] == []
    assert evidence["edges"] == []
    assert [node["object_id"] for node in evidence["nodes"]] == ["1"]


def test_unresolved_name_returns_no_candidates_not_whole_graph():
    question = {
        "imageId": "img",
        "semantic": [{"operation": "select", "dependencies": [], "argument": "bench (-)"}],
    }
    evidence = build_oracle_evidence("q", question, _graph())
    assert evidence["operations"][0]["reason"] == "no_exact_name_candidates"
    assert evidence["nodes"] == []


def test_exact_name_can_return_multiple_auditable_candidates():
    question = {
        "imageId": "img",
        "semantic": [{"operation": "select", "dependencies": [], "argument": "cat (-)"}],
    }
    evidence = build_oracle_evidence("q", question, _graph())
    assert evidence["operations"][0]["object_ids"] == ["2", "3"]
    assert [node["object_id"] for node in evidence["nodes"]] == ["2", "3"]


def test_output_is_deterministic_and_hash_stable():
    first = build_oracle_evidence("q", _question(), _graph())
    second = build_oracle_evidence("q", copy.deepcopy(_question()), copy.deepcopy(_graph()))
    assert first == second
    assert first["evidence_sha256"] == second["evidence_sha256"]


def test_missing_graph_and_bad_program_fail_explicitly():
    with pytest.raises(KeyError, match="no scene graph"):
        build_oracle_evidence("q", _question(), {})
    for semantic in (None, [], "select", [None]):
        with pytest.raises(ValueError):
            build_oracle_evidence("q", {"imageId": "img", "semantic": semantic}, _graph())
    with pytest.raises(ValueError, match="invalid dependencies"):
        build_oracle_evidence("q", {
            "imageId": "img",
            "semantic": [
                {"operation": "select", "dependencies": [], "argument": "rug (1)"},
                {"operation": "exist", "dependencies": [0, 0], "argument": "?"},
            ],
        }, _graph())


def test_empty_duplicate_and_malformed_ids_are_rejected_or_unresolved():
    with pytest.raises(ValueError, match="Empty explicit object ID"):
        build_oracle_evidence("q", {
            "imageId": "img",
            "semantic": [{"operation": "select", "dependencies": [], "argument": "rug ()"}],
        }, _graph())
    with pytest.raises(ValueError, match="empty object ID"):
        build_oracle_evidence("q", _question(), {"img": {"objects": {"": {"name": "rug"}}}})
    duplicate = _graph()
    duplicate["img"]["objects"][" 1"] = copy.deepcopy(duplicate["img"]["objects"]["1"])
    with pytest.raises(ValueError, match="Duplicate scene graph object ID"):
        build_oracle_evidence("q", _question(), duplicate)
    malformed = _question()
    malformed["semantic"][2]["argument"] = "not-a-relation"
    evidence = build_oracle_evidence("q", malformed, _graph())
    assert evidence["operations"][2]["reason"] == "invalid_relation_argument"


def test_frozen_32_question_coverage_and_regression_cases():
    questions = json.loads((FROZEN / "questions.json").read_text(encoding="utf-8"))
    graphs = json.loads((FROZEN / "scene_graphs/scene_graphs.json").read_text(encoding="utf-8"))
    records, coverage = build_oracle_evidence_dataset(questions, graphs)
    assert len(records) == coverage["question_count"] == 32
    assert coverage["image_count"] == 32
    assert len(coverage["per_question"]) == 32
    assert {record["image_id"] for record in records} == set(graphs)
    assert coverage["operation_count"] == sum(
        item["operation_count"] for item in coverage["per_question"]
    )
    assert coverage["mapped_operation_count"] + coverage["unresolved_operation_count"] == coverage["operation_count"]
    assert {"09270883", "00754835", "03680627"}.issubset({r["question_id"] for r in records})
    for record in records:
        graph = graphs[record["image_id"]]["objects"]
        for edge in record["edges"]:
            assert {
                "object": edge["target"], "name": edge["relation"],
            } in graph[edge["source"]]["relations"]
