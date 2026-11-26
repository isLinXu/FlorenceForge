"""Answer-free, auditable Oracle Evidence from GQA programs and scene graphs.

This is a diagnostic upper-bound input, not a deployable predictor. The adapter
reads only ``imageId`` and ``semantic`` from each question. Gold answers,
natural-language answers, entailments, equivalence sets, and answer annotations
are deliberately excluded. It never invents taxonomy matches or graph edges.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping, Sequence

_EXPLICIT_ID = re.compile(r"^(.*?)\s*\(([^()]*)\)\s*$")


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _split_explicit_id(argument: str) -> tuple[str, str | None]:
    match = _EXPLICIT_ID.match(argument)
    if match is None:
        return argument.strip(), None
    label = match.group(1).strip()
    object_id = match.group(2).strip()
    if not object_id:
        raise ValueError(f"Empty explicit object ID in argument: {argument!r}")
    if not label:
        raise ValueError(f"Empty object label in argument: {argument!r}")
    return label, object_id


def _validate_graph(graph: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    objects = graph.get("objects")
    if not isinstance(objects, Mapping):
        raise ValueError("Scene graph objects must be a mapping")
    validated = {}
    for object_id, node in objects.items():
        object_id = str(object_id).strip()
        if not object_id:
            raise ValueError("Scene graph contains an empty object ID")
        if object_id in validated:
            raise ValueError(f"Duplicate scene graph object ID: {object_id}")
        if not isinstance(node, Mapping) or not str(node.get("name") or "").strip():
            raise ValueError(f"Scene graph object {object_id} has no valid name")
        relations = node.get("relations", [])
        if not isinstance(relations, Sequence) or isinstance(relations, (str, bytes)):
            raise ValueError(f"Scene graph object {object_id} has invalid relations")
        validated[object_id] = node
    return validated


def _node_record(object_id: str, node: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "object_id": object_id,
        "name": str(node["name"]),
        "attributes": sorted({str(value) for value in node.get("attributes", [])}),
        "x": node.get("x"),
        "y": node.get("y"),
        "w": node.get("w"),
        "h": node.get("h"),
    }


def _has_edge(
    objects: Mapping[str, Mapping[str, Any]], source: str, relation: str, target: str
) -> bool:
    if source not in objects or target not in objects:
        return False
    return any(
        isinstance(edge, Mapping)
        and str(edge.get("object")) == target
        and str(edge.get("name")) == relation
        for edge in objects[source].get("relations", [])
    )


def _attribute_match(
    node: Mapping[str, Any], attribute: str, argument: str,
    graph: Mapping[str, Any],
) -> bool:
    negate = argument.startswith("not(") and argument.endswith(")")
    expected = argument[4:-1].strip() if negate else argument.strip()
    if attribute == "hposition":
        width = graph.get("width")
        try:
            center = float(node["x"]) + float(node["w"]) / 2
            midpoint = float(width) / 2
        except (KeyError, TypeError, ValueError):
            return False
        actual = "left" if center < midpoint else "right"
        matched = actual == expected
    else:
        values = {str(value).strip().lower() for value in node.get("attributes", [])}
        matched = expected.lower() in values
    return not matched if negate else matched


def build_oracle_evidence(
    question_id: str,
    question: Mapping[str, Any],
    scene_graphs: Mapping[str, Any],
) -> dict[str, Any]:
    """Build one deterministic evidence record without accessing answer fields."""
    image_id = str(question.get("imageId") or "").strip()
    if not image_id:
        raise ValueError(f"Question {question_id} has no imageId")
    if image_id not in scene_graphs:
        raise KeyError(f"Question {question_id} has no scene graph for image {image_id}")
    graph = scene_graphs[image_id]
    if not isinstance(graph, Mapping):
        raise ValueError(f"Scene graph {image_id} must be a mapping")
    objects = _validate_graph(graph)
    semantic = question.get("semantic")
    if not isinstance(semantic, Sequence) or isinstance(semantic, (str, bytes)) or not semantic:
        raise ValueError(f"Question {question_id} has no valid semantic program")

    nodes: dict[str, dict[str, Any]] = {}
    edges: dict[tuple[str, str, str], dict[str, Any]] = {}
    operations: list[dict[str, Any]] = []
    outputs: list[set[str]] = []
    evidence_outputs: list[set[str]] = []
    statuses: list[str] = []

    def add_node(object_id: str) -> None:
        nodes[object_id] = _node_record(object_id, objects[object_id])

    def add_edge(source: str, relation: str, target: str) -> str:
        key = (source, relation, target)
        edges[key] = {
            "source": source,
            "source_name": str(objects[source]["name"]),
            "relation": relation,
            "target": target,
            "target_name": str(objects[target]["name"]),
        }
        add_node(source)
        add_node(target)
        return f"{source}|{relation}|{target}"

    for index, raw_operation in enumerate(semantic):
        if not isinstance(raw_operation, Mapping):
            raise ValueError(f"Question {question_id} operation {index} is not a mapping")
        name = str(raw_operation.get("operation") or "").strip().lower()
        argument = str(raw_operation.get("argument") or "").strip()
        dependencies = raw_operation.get("dependencies", [])
        if not name:
            raise ValueError(f"Question {question_id} operation {index} has no name")
        if not isinstance(dependencies, Sequence) or isinstance(dependencies, (str, bytes)):
            raise ValueError(f"Question {question_id} operation {index} has invalid dependencies")
        if (
            any(type(value) is not int or value < 0 or value >= index for value in dependencies)
            or len(set(dependencies)) != len(dependencies)
        ):
            raise ValueError(f"Question {question_id} operation {index} has invalid dependencies")
        record: dict[str, Any] = {
            "operation_index": index,
            "operation": name,
            "dependencies": list(dependencies),
            "argument": argument,
            "status": "mapped",
            "reason": None,
            "object_ids": [],
            "edge_ids": [],
        }
        dependency_objects = set().union(*(outputs[value] for value in dependencies)) if dependencies else set()
        dependency_evidence = set().union(*(evidence_outputs[value] for value in dependencies)) if dependencies else set()
        dependency_unresolved = any(statuses[value] == "unresolved" for value in dependencies)
        result: set[str] = set()
        evidence_result = set(dependency_evidence)
        record["reference_object_ids"] = sorted(dependency_evidence)

        if name == "select":
            label, explicit_id = _split_explicit_id(argument)
            if label == "scene" and explicit_id is None:
                record["scene"] = {
                    key: graph.get(key) for key in ("width", "height", "location", "weather")
                }
            elif explicit_id is not None and explicit_id != "-":
                if explicit_id not in objects:
                    record.update(status="unresolved", reason="explicit_object_id_missing")
                else:
                    result = {explicit_id}
            else:
                # An unresolved ID is an exact-label candidate set, never a guessed node.
                result = {
                    object_id for object_id, node in objects.items()
                    if str(node["name"]).strip().lower() == label.lower()
                }
                if not result:
                    record.update(status="unresolved", reason="no_exact_name_candidates")
            for object_id in result:
                add_node(object_id)

        elif name in {"relate", "verify rel"}:
            if dependency_unresolved:
                record.update(status="unresolved", reason="dependency_unresolved")
            else:
                try:
                    relation_argument, explicit_id = _split_explicit_id(argument)
                    parts = [part.strip() for part in relation_argument.split(",")]
                    if len(parts) != 3 or not parts[1] or parts[2] not in {"s", "o"}:
                        raise ValueError("invalid relation argument")
                    target_label, relation, direction = parts
                except ValueError:
                    record.update(status="unresolved", reason="invalid_relation_argument")
                else:
                    if explicit_id not in {None, "-"} and explicit_id not in objects:
                        record.update(status="unresolved", reason="explicit_object_id_missing")
                    else:
                        target_ids = (
                            {explicit_id} if explicit_id not in {None, "-"}
                            else set(objects)
                        )
                        for anchor in sorted(dependency_evidence):
                            for target in sorted(target_ids):
                                if target == anchor or target not in objects:
                                    continue
                                if explicit_id in {None, "-"} and target_label != "_":
                                    if str(objects[target]["name"]).strip().lower() != target_label.lower():
                                        continue
                                source, destination = (
                                    (target, anchor) if direction == "s" else (anchor, target)
                                )
                                if _has_edge(objects, source, relation, destination):
                                    edge_id = add_edge(source, relation, destination)
                                    record["edge_ids"].append(edge_id)
                                    if name == "relate":
                                        result.add(target)
                        if name == "verify rel":
                            result = set(dependency_objects)

        elif name.startswith("filter "):
            if dependency_unresolved:
                record.update(status="unresolved", reason="dependency_unresolved")
            else:
                attribute = name[len("filter "):].strip()
                if not attribute or not argument:
                    record.update(status="unresolved", reason="invalid_filter_argument")
                else:
                    result = {
                        object_id for object_id in dependency_objects
                        if _attribute_match(objects[object_id], attribute, argument, graph)
                    }
                    record["attribute"] = attribute
                    for object_id in result:
                        add_node(object_id)

        elif name in {
            "query", "exist", "choose hposition", "same color", "and", "or",
        } or name.startswith("verify "):
            if dependency_unresolved:
                record.update(status="unresolved", reason="dependency_unresolved")
            else:
                result = set(dependency_objects)
                if name == "query" and not argument:
                    record.update(status="unresolved", reason="empty_query_attribute")
                elif name == "same color" and len(dependencies) != 2:
                    record.update(status="unresolved", reason="same_color_requires_two_dependencies")

        else:
            record.update(status="unresolved", reason="unsupported_operation")

        if name in {"select", "relate"}:
            evidence_result = set(result)
        record["object_ids"] = sorted(result)
        record["edge_ids"] = sorted(set(record["edge_ids"]))
        operations.append(record)
        outputs.append(result)
        evidence_outputs.append(evidence_result)
        statuses.append(record["status"])

    ordered_nodes = [nodes[key] for key in sorted(nodes)]
    ordered_edges = [edges[key] for key in sorted(edges)]
    text_lines = []
    scene_operations = [operation for operation in operations if "scene" in operation]
    if scene_operations:
        scene = scene_operations[0]["scene"]
        text_lines.append(
            f"Scene {image_id}: width={scene['width']}, height={scene['height']}, "
            f"location={scene.get('location')}, weather={scene.get('weather')}."
        )
    for node in ordered_nodes:
        attributes = ", ".join(node["attributes"]) or "none"
        text_lines.append(
            f"Object {node['object_id']} ({node['name']}): attributes={attributes}; "
            f"bbox=(x={node['x']}, y={node['y']}, w={node['w']}, h={node['h']})."
        )
    for edge in ordered_edges:
        text_lines.append(
            f"Relation: {edge['source_name']} ({edge['source']}) "
            f"--{edge['relation']}--> {edge['target_name']} ({edge['target']})."
        )
    if not text_lines:
        text_lines.append("No scene-graph evidence was resolved for this program.")
    mapped = sum(operation["status"] == "mapped" for operation in operations)
    record = {
        "schema_version": 1,
        "question_id": str(question_id),
        "image_id": image_id,
        "input_policy": {
            "question_fields": ["imageId", "semantic"],
            "scene_graph_fields": ["width", "height", "location", "weather", "objects"],
            "gold_answer_used": False,
            "whole_graph_fallback": False,
        },
        "operations": operations,
        "nodes": ordered_nodes,
        "edges": ordered_edges,
        "evidence_text": "\n".join(text_lines),
        "coverage": {
            "operation_count": len(operations),
            "mapped_operation_count": mapped,
            "unresolved_operation_count": len(operations) - mapped,
            "node_count": len(ordered_nodes),
            "edge_count": len(ordered_edges),
        },
    }
    record["evidence_sha256"] = _canonical_hash(record)
    return record


def build_oracle_evidence_dataset(
    questions: Mapping[str, Any], scene_graphs: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build ordered evidence plus per-question and aggregate coverage."""
    records = [
        build_oracle_evidence(str(question_id), question, scene_graphs)
        for question_id, question in questions.items()
    ]
    per_question = []
    for record in records:
        unresolved = [
            {
                "operation_index": operation["operation_index"],
                "operation": operation["operation"],
                "reason": operation["reason"],
            }
            for operation in record["operations"]
            if operation["status"] == "unresolved"
        ]
        per_question.append({
            "question_id": record["question_id"],
            "image_id": record["image_id"],
            **record["coverage"],
            "unresolved_operations": unresolved,
            "evidence_sha256": record["evidence_sha256"],
        })
    coverage = {
        "schema_version": 1,
        "question_count": len(records),
        "image_count": len({record["image_id"] for record in records}),
        "operation_count": sum(item["operation_count"] for item in per_question),
        "mapped_operation_count": sum(item["mapped_operation_count"] for item in per_question),
        "unresolved_operation_count": sum(item["unresolved_operation_count"] for item in per_question),
        "root_unresolved_operation_count": sum(
            entry["reason"] != "dependency_unresolved"
            for item in per_question for entry in item["unresolved_operations"]
        ),
        "propagated_unresolved_operation_count": sum(
            entry["reason"] == "dependency_unresolved"
            for item in per_question for entry in item["unresolved_operations"]
        ),
        "questions_with_unresolved": [
            item["question_id"] for item in per_question if item["unresolved_operation_count"]
        ],
        "per_question": per_question,
    }
    return records, coverage
