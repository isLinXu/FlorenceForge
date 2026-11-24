import copy
import hashlib
import json
from pathlib import Path

from florence_forge.evaluation.gqa_target_order import (
    build_target_order_dataset,
    build_target_order_evidence,
)

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data/gqa/val_balanced_dev_seed20261028_n256/smoke_seed42_n32"
E6_EVIDENCE = ROOT / "runs/gqa_diagnostic_dev_v1_smoke_n32/e6_oracle/evidence.jsonl"
PRIMARY_TARGETS = {
    "0693888": "2743845",
    "04250828": "2119909",
    "00352660": "1296622",
}


def _records():
    return [
        json.loads(line) for line in E6_EVIDENCE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _rehash(record):
    unsigned = {key: value for key, value in record.items() if key != "evidence_sha256"}
    payload = json.dumps(unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    record["evidence_sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return record


def _fact_multiset(record, key):
    return sorted(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for value in record[key]
    )


def test_primary_terminal_targets_appear_first():
    by_id = {record["question_id"]: record for record in _records()}
    for question_id, target_id in PRIMARY_TARGETS.items():
        result = build_target_order_evidence(by_id[question_id])
        assert result["nodes"][0]["object_id"] == target_id
        assert result["terminal_query_object_ids"] == [target_id]
        assert result["mode"] == "oracle_target_order"
        assert result["base_evidence_sha256"] == by_id[question_id]["evidence_sha256"]
        assert result["evidence_text"].splitlines()[0].startswith(
            f"Object {target_id} ("
        )


def test_all_facts_and_non_target_relative_order_are_unchanged():
    for record in _records():
        result = build_target_order_evidence(record)
        assert result["fact_multiset_unchanged"] is True
        for key in ("nodes", "edges", "operations"):
            assert _fact_multiset(result, key) == _fact_multiset(record, key)
        targets = set(result["terminal_query_object_ids"])
        before_nodes = [node["object_id"] for node in record["nodes"]]
        after_nodes = [node["object_id"] for node in result["nodes"]]
        assert [value for value in after_nodes if value not in targets] == [
            value for value in before_nodes if value not in targets
        ]
        before_edges = [
            edge for edge in record["edges"]
            if edge["source"] not in targets and edge["target"] not in targets
        ]
        after_edges = [
            edge for edge in result["edges"]
            if edge["source"] not in targets and edge["target"] not in targets
        ]
        assert after_edges == before_edges


def test_target_incident_edges_are_prioritized_without_changing_fields():
    record = next(row for row in _records() if row["question_id"] == "04250828")
    result = build_target_order_evidence(record)
    assert result["edges"][0]["relation"] == "wearing"
    assert result["edges"][0] == record["edges"][1]
    assert result["edges"][1] == record["edges"][0]


def test_transform_and_hashes_are_deterministic_without_answer_text():
    record = _records()[0]
    first = build_target_order_evidence(record)
    second = build_target_order_evidence(copy.deepcopy(record))
    assert first == second
    assert first["evidence_sha256"] == second["evidence_sha256"]
    assert "Target answer is" not in first["evidence_text"]
    assert "Target answer is" not in json.dumps(first, ensure_ascii=False)


def test_missing_or_empty_terminal_query_never_guesses_targets():
    source = next(row for row in _records() if row["question_id"] == "00352660")
    for operation, object_ids in (("exist", ["1296622"]), ("query", [])):
        record = copy.deepcopy(source)
        record["operations"][-1]["operation"] = operation
        record["operations"][-1]["object_ids"] = object_ids
        _rehash(record)
        result = build_target_order_evidence(record)
        assert result["terminal_query_object_ids"] == []
        assert result["nodes"] == record["nodes"]
        assert result["edges"] == record["edges"]
        assert result["evidence_text"] == record["evidence_text"]


def test_frozen_32_question_coverage_is_complete_and_ordered():
    questions = json.loads((FROZEN / "questions.json").read_text(encoding="utf-8"))
    records = _records()
    results, manifest = build_target_order_dataset(records)
    assert [row["question_id"] for row in results] == list(questions)
    assert len(results) == manifest["question_count"] == 32
    assert len(manifest["per_question"]) == 32
    assert {row["question_id"] for row in results} == set(questions)
    assert all(row["fact_multiset_unchanged"] for row in manifest["per_question"])
    assert manifest["facts_added"] is False
    assert manifest["gold_answer_used"] is False
