"""Reorder frozen Oracle Evidence around terminal-query targets only.

The input facts are diagnostic Oracle Evidence. This transform never reads gold
answers, adds nodes or edges, changes attributes, or edits semantic operations.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from typing import Any, Mapping, Sequence

TARGET_ORDER_MODE = "oracle_target_order"


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_base_record(record: Mapping[str, Any]) -> None:
    if not isinstance(record, Mapping):
        raise ValueError("Oracle Evidence record must be a mapping")
    unsigned = {key: value for key, value in record.items() if key != "evidence_sha256"}
    if record.get("evidence_sha256") != _canonical_hash(unsigned):
        raise ValueError(f"Base evidence hash mismatch for {record.get('question_id')}")
    if not isinstance(record.get("operations"), Sequence) or isinstance(
        record["operations"], (str, bytes)
    ):
        raise ValueError("Oracle Evidence operations must be a sequence")
    if not isinstance(record.get("nodes"), Sequence) or isinstance(
        record["nodes"], (str, bytes)
    ) or not isinstance(record.get("edges"), Sequence) or isinstance(
        record["edges"], (str, bytes)
    ):
        raise ValueError("Oracle Evidence nodes and edges must be sequences")


def _serialize_evidence(record: Mapping[str, Any]) -> str:
    """Use the exact E6 text grammar while consuming the reordered records."""
    lines = []
    scene_operations = [
        operation for operation in record["operations"] if "scene" in operation
    ]
    if scene_operations:
        scene = scene_operations[0]["scene"]
        lines.append(
            f"Scene {record['image_id']}: width={scene['width']}, height={scene['height']}, "
            f"location={scene.get('location')}, weather={scene.get('weather')}."
        )
    for node in record["nodes"]:
        attributes = ", ".join(node["attributes"]) or "none"
        lines.append(
            f"Object {node['object_id']} ({node['name']}): attributes={attributes}; "
            f"bbox=(x={node['x']}, y={node['y']}, w={node['w']}, h={node['h']})."
        )
    for edge in record["edges"]:
        lines.append(
            f"Relation: {edge['source_name']} ({edge['source']}) "
            f"--{edge['relation']}--> {edge['target_name']} ({edge['target']})."
        )
    return "\n".join(lines) or "No scene-graph evidence was resolved for this program."


def _fact_multiset(record: Mapping[str, Any]) -> dict[str, list[str]]:
    return {
        key: sorted(
            json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            for value in record[key]
        )
        for key in ("nodes", "edges", "operations")
    }


def build_target_order_evidence(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return one hash-audited record with terminal-query targets first."""
    _validate_base_record(record)
    before = deepcopy(dict(record))
    candidate = deepcopy(dict(record))
    operations = candidate["operations"]
    terminal = operations[-1] if operations else None
    targets = []
    if (
        isinstance(terminal, Mapping)
        and terminal.get("operation") == "query"
        and isinstance(terminal.get("object_ids"), Sequence)
        and not isinstance(terminal["object_ids"], (str, bytes))
    ):
        targets = [str(value) for value in terminal["object_ids"]]

    if targets:
        target_set = set(targets)
        candidate["nodes"] = [
            node for node in candidate["nodes"] if node["object_id"] in target_set
        ] + [
            node for node in candidate["nodes"] if node["object_id"] not in target_set
        ]
        candidate["edges"] = [
            edge for edge in candidate["edges"]
            if edge["source"] in target_set or edge["target"] in target_set
        ] + [
            edge for edge in candidate["edges"]
            if edge["source"] not in target_set and edge["target"] not in target_set
        ]
    candidate["evidence_text"] = _serialize_evidence(candidate)
    if _fact_multiset(before) != _fact_multiset(candidate):
        raise AssertionError("Target-order transform changed the evidence facts")

    candidate["mode"] = TARGET_ORDER_MODE
    candidate["base_evidence_sha256"] = before["evidence_sha256"]
    candidate["terminal_query_object_ids"] = targets
    candidate["fact_multiset_unchanged"] = True
    candidate["evidence_sha256"] = _canonical_hash({
        key: value for key, value in candidate.items() if key != "evidence_sha256"
    })
    return candidate


def build_target_order_dataset(
    records: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build ordered E8 records and a per-question reorder manifest."""
    candidates = [build_target_order_evidence(record) for record in records]
    source_ids = [str(record.get("question_id")) for record in records]
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("Oracle Evidence contains duplicate question IDs")
    per_question = []
    for before, after in zip(records, candidates):
        per_question.append({
            "question_id": after["question_id"],
            "image_id": after["image_id"],
            "base_evidence_sha256": before["evidence_sha256"],
            "evidence_sha256": after["evidence_sha256"],
            "terminal_query_object_ids": after["terminal_query_object_ids"],
            "node_order_before": [node["object_id"] for node in before["nodes"]],
            "node_order_after": [node["object_id"] for node in after["nodes"]],
            "edge_order_before": [
                f"{edge['source']}|{edge['relation']}|{edge['target']}"
                for edge in before["edges"]
            ],
            "edge_order_after": [
                f"{edge['source']}|{edge['relation']}|{edge['target']}"
                for edge in after["edges"]
            ],
            "evidence_text_changed": before["evidence_text"] != after["evidence_text"],
            "fact_multiset_unchanged": True,
        })
    manifest = {
        "schema_version": 1,
        "mode": TARGET_ORDER_MODE,
        "question_count": len(candidates),
        "targeted_question_count": sum(
            bool(item["terminal_query_object_ids"]) for item in per_question
        ),
        "text_changed_question_count": sum(
            item["evidence_text_changed"] for item in per_question
        ),
        "ordering_rule": {
            "nodes": "terminal query targets first; stable original order within partitions",
            "edges": "edges incident to targets first; stable original order within partitions",
        },
        "facts_added": False,
        "gold_answer_used": False,
        "per_question": per_question,
    }
    return candidates, manifest
