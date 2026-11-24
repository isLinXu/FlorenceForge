"""Pure, model-free primitives for the frozen GQA E10 protocol.

This module deliberately does not download data, load a model, or build Oracle
model input.  It provides a small executable semantics for eligible questions,
field-provenance checks, localized interventions, and crop geometry.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
from collections.abc import Mapping, Sequence
from typing import Any

_EXPLICIT_ID = re.compile(r"^(.*?)\s*\(([^()]*)\)\s*$")
_HEX_256 = re.compile(r"^[0-9a-f]{64}$")


def canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _split_explicit_id(argument: str) -> tuple[str, str | None]:
    match = _EXPLICIT_ID.match(argument)
    if not match:
        return argument.strip(), None
    label, object_id = match.group(1).strip(), match.group(2).strip()
    if not label or not object_id:
        raise ValueError(f"Malformed explicit object ID: {argument!r}")
    return label, object_id


def _attribute_values(node: Mapping[str, Any], attribute: str) -> set[str]:
    attributes = node.get("attributes", {})
    if isinstance(attributes, Mapping):
        value = attributes.get(attribute)
        if value is None:
            return set()
        values = value if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) else [value]
    elif attribute in {"attr", "attribute"} and isinstance(attributes, Sequence):
        values = attributes
    else:
        # Untyped GQA attribute lists cannot identify a query's attribute type.
        return set()
    return {str(item).strip().lower() for item in values if str(item).strip()}


def _attribute_match(node: Mapping[str, Any], attribute: str, argument: str) -> bool:
    negate = argument.startswith("not(") and argument.endswith(")")
    expected = argument[4:-1].strip() if negate else argument.strip()
    if not expected:
        raise ValueError("Empty attribute argument")
    values = _attribute_values(node, attribute)
    # Filtering an untyped list remains useful for E6-compatible scene graphs.
    if not values and isinstance(node.get("attributes"), Sequence) and not isinstance(
        node.get("attributes"), (str, bytes, Mapping)
    ):
        values = {
            str(item).strip().lower()
            for item in node["attributes"]
            if str(item).strip()
        }
    matched = expected.lower() in values
    return not matched if negate else matched


def _has_edge(
    objects: Mapping[str, Mapping[str, Any]], source: str, relation: str, target: str
) -> bool:
    if source not in objects or target not in objects:
        return False
    relations = objects[source].get("relations", [])
    return any(
        isinstance(edge, Mapping)
        and str(edge.get("object")) == target
        and str(edge.get("name")) == relation
        for edge in relations
    )


def execute_structured_program(
    state: Mapping[str, Any], program: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Execute the limited E10 semantics without consulting answer annotations.

    Supported terminals are ``query``, ``exist`` and ``verify``.  Unsupported
    operations and ambiguous multi-value queries fail explicitly instead of
    being rescued with a gold answer or a whole-graph fallback.
    """
    objects = state.get("objects")
    if not isinstance(objects, Mapping) or not objects:
        raise ValueError("Structured state requires a non-empty objects mapping")
    if not isinstance(program, Sequence) or isinstance(program, (str, bytes)) or not program:
        raise ValueError("A non-empty semantic program is required")

    outputs: list[set[str]] = []
    terminal_answers: list[str | None] = []
    records: list[dict[str, Any]] = []
    for index, raw_operation in enumerate(program):
        if not isinstance(raw_operation, Mapping):
            raise ValueError(f"Operation {index} must be an object")
        name = str(raw_operation.get("operation") or "").strip().lower()
        argument = str(raw_operation.get("argument") or "").strip()
        dependencies = raw_operation.get("dependencies", [])
        if not name:
            raise ValueError(f"Operation {index} has no name")
        if (
            not isinstance(dependencies, Sequence)
            or isinstance(dependencies, (str, bytes))
            or any(type(value) is not int or value < 0 or value >= index for value in dependencies)
            or len(set(dependencies)) != len(dependencies)
        ):
            raise ValueError(f"Operation {index} has invalid dependencies")
        current = set().union(*(outputs[value] for value in dependencies)) if dependencies else set()
        answer: str | None = None
        record: dict[str, Any] = {
            "operation_index": index,
            "operation": name,
            "dependencies": list(dependencies),
            "argument": argument,
        }

        if name == "select":
            label, explicit_id = _split_explicit_id(argument)
            if explicit_id is not None and explicit_id != "-":
                if explicit_id not in objects:
                    raise ValueError(f"Explicit object {explicit_id!r} is missing")
                current = {explicit_id}
            else:
                current = {
                    object_id
                    for object_id, node in objects.items()
                    if str(node.get("name") or "").strip().lower() == label.lower()
                }
        elif name.startswith("filter "):
            attribute = name[len("filter "):].strip()
            if not attribute or not argument:
                raise ValueError("Invalid filter operation")
            current = {
                object_id
                for object_id in current
                if _attribute_match(objects[object_id], attribute, argument)
            }
        elif name in {"relate", "verify rel"}:
            relation_argument, explicit_id = _split_explicit_id(argument)
            parts = [part.strip() for part in relation_argument.split(",")]
            if len(parts) != 3 or not parts[1] or parts[2] not in {"s", "o"}:
                raise ValueError(f"Invalid relation argument: {argument!r}")
            target_label, relation, direction = parts
            candidates = {explicit_id} if explicit_id not in {None, "-"} else set(objects)
            related: set[str] = set()
            for anchor in sorted(current):
                for target in sorted(candidates):
                    if target == anchor or target not in objects:
                        continue
                    if explicit_id in {None, "-"} and target_label != "_":
                        if str(objects[target].get("name") or "").lower() != target_label.lower():
                            continue
                    source, destination = (target, anchor) if direction == "s" else (anchor, target)
                    if _has_edge(objects, source, relation, destination):
                        related.add(target)
            if name == "verify rel":
                answer = "yes" if related else "no"
            else:
                current = related
        elif name == "query":
            if not argument:
                raise ValueError("Query requires an attribute")
            values = set().union(*(_attribute_values(objects[object_id], argument) for object_id in current)) if current else set()
            answer = sorted(values)[0] if len(values) == 1 else "unknown"
        elif name == "exist":
            answer = "yes" if current else "no"
        elif name.startswith("verify "):
            attribute = name[len("verify "):].strip()
            if not attribute or not argument:
                raise ValueError("Invalid verify operation")
            matched = bool(current) and all(
                _attribute_match(objects[object_id], attribute, argument)
                for object_id in current
            )
            answer = "yes" if matched else "no"
        else:
            raise ValueError(f"Unsupported E10 operation: {name!r}")

        outputs.append(set(current))
        terminal_answers.append(answer)
        record["object_ids"] = sorted(current)
        record["answer"] = answer
        records.append(record)

    final_answer = terminal_answers[-1]
    if final_answer is None:
        raise ValueError("E10 program must terminate in query, exist, or verify")
    return {
        "answer": final_answer,
        "status": "answered" if final_answer != "unknown" else "unanswerable",
        "operations": records,
        "terminal_object_ids": sorted(outputs[-1]),
    }


def compute_counterfactual_answers(
    question: Mapping[str, Any], states: Mapping[str, Mapping[str, Any]]
) -> dict[str, str]:
    """Compute labels using only ``semantic``; answer fields are never read."""
    program = question.get("semantic")
    if not isinstance(program, Sequence) or isinstance(program, (str, bytes)):
        raise ValueError("Question requires a semantic program")
    return {
        name: execute_structured_program(state, program)["answer"]
        for name, state in states.items()
    }


def validate_counterfactual_label(
    original_answer: str, modified_answer: str, label: str
) -> None:
    if label == "answer-changed":
        valid = modified_answer != original_answer and modified_answer != "unknown"
    elif label == "answer-invariant":
        valid = modified_answer == original_answer and modified_answer != "unknown"
    elif label in {"unanswerable", "unanswerable_by_tool_evidence_only"}:
        valid = modified_answer == "unknown"
    else:
        raise ValueError(f"Unknown counterfactual label: {label!r}")
    if not valid:
        raise ValueError(
            f"Invalid {label} label: original={original_answer!r}, modified={modified_answer!r}"
        )


def validate_observation_provenance(
    observation: Mapping[str, Any],
    raw_outputs: Mapping[str, str],
    *,
    allowed_parsers: set[str] | None = None,
) -> None:
    """Reject fields that cannot be traced to a frozen raw tool output."""
    for key in ("question_id", "image_id", "strategy", "source_trajectory_sha256", "fields"):
        if key not in observation:
            raise ValueError(f"Observation is missing {key}")
    if not _HEX_256.match(str(observation["source_trajectory_sha256"])):
        raise ValueError("Invalid source trajectory SHA-256")
    fields = observation["fields"]
    if not isinstance(fields, Sequence) or isinstance(fields, (str, bytes)):
        raise ValueError("Observation fields must be a sequence")
    seen_paths: set[str] = set()
    for field in fields:
        if not isinstance(field, Mapping):
            raise ValueError("Every observation field must be an object")
        path = str(field.get("field_path") or "")
        if not path.startswith("/") or path in seen_paths:
            raise ValueError(f"Invalid or duplicate field path: {path!r}")
        seen_paths.add(path)
        step_id = str(field.get("source_step_id") or "")
        if step_id not in raw_outputs:
            raise ValueError(f"Field {path} has no raw source step")
        raw = raw_outputs[step_id]
        if hashlib.sha256(raw.encode("utf-8")).hexdigest() != field.get("raw_output_sha256"):
            raise ValueError(f"Field {path} has a raw-output hash mismatch")
        if type(field.get("source_attempt")) is not int or field["source_attempt"] < 1:
            raise ValueError(f"Field {path} has an invalid source attempt")
        provenance_type = field.get("provenance_type")
        locator = field.get("raw_span_or_box")
        if provenance_type == "verbatim":
            if not isinstance(locator, Mapping) or type(locator.get("start")) is not int or type(locator.get("end")) is not int:
                raise ValueError(f"Verbatim field {path} requires a raw span")
            start, end = locator["start"], locator["end"]
            if start < 0 or end <= start or end > len(raw) or raw[start:end] != str(field.get("value")):
                raise ValueError(f"Verbatim field {path} does not match its raw span")
        elif provenance_type == "deterministic_parse":
            parser_id = str(field.get("parser_id") or "")
            if not parser_id or (allowed_parsers is not None and parser_id not in allowed_parsers):
                raise ValueError(f"Field {path} uses an unapproved parser")
            if not locator:
                raise ValueError(f"Parsed field {path} requires a raw span or box")
        else:
            raise ValueError(f"Field {path} has unsupported provenance {provenance_type!r}")


def _pointer_parts(pointer: str) -> list[str]:
    if not pointer.startswith("/") or pointer == "/":
        raise ValueError(f"Invalid JSON pointer: {pointer!r}")
    return [part.replace("~1", "/").replace("~0", "~") for part in pointer[1:].split("/")]


def _parent_for_pointer(document: Any, pointer: str) -> tuple[Any, str]:
    parts = _pointer_parts(pointer)
    current = document
    for part in parts[:-1]:
        current = current[int(part)] if isinstance(current, list) else current[part]
    return current, parts[-1]


def _changed_paths(before: Any, after: Any, prefix: str = "") -> set[str]:
    if type(before) is not type(after):
        return {prefix or "/"}
    if isinstance(before, Mapping):
        changed: set[str] = set()
        for key in set(before) | set(after):
            path = f"{prefix}/{str(key).replace('~', '~0').replace('/', '~1')}"
            if key not in before or key not in after:
                changed.add(path)
            else:
                changed |= _changed_paths(before[key], after[key], path)
        return changed
    if isinstance(before, list):
        if len(before) != len(after):
            return {prefix or "/"}
        changed = set()
        for index, (left, right) in enumerate(zip(before, after)):
            changed |= _changed_paths(left, right, f"{prefix}/{index}")
        return changed
    return set() if before == after else {prefix or "/"}


def apply_field_intervention(
    observation: Mapping[str, Any],
    pointer: str,
    operation: str,
    *,
    value: Any = None,
    derived_updates: Mapping[str, Any] | None = None,
    allowed_changed_paths: set[str] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Apply one field change and prove that no undeclared field changed."""
    modified = copy.deepcopy(dict(observation))
    parent, key = _parent_for_pointer(modified, pointer)
    derived_updates = dict(derived_updates or {})
    if pointer in derived_updates:
        raise ValueError("The target field cannot also be a derived update")
    allowed = {pointer} | set(allowed_changed_paths or set())
    if operation == "replace":
        if isinstance(parent, list):
            parent[int(key)] = copy.deepcopy(value)
        else:
            if key not in parent:
                raise KeyError(pointer)
            parent[key] = copy.deepcopy(value)
    elif operation == "delete":
        if isinstance(parent, list):
            raise ValueError("List-item deletion is disallowed because it shifts provenance paths")
        if key not in parent:
            raise KeyError(pointer)
        del parent[key]
    else:
        raise ValueError(f"Unsupported field intervention: {operation!r}")
    for derived_pointer, derived_value in derived_updates.items():
        derived_parent, derived_key = _parent_for_pointer(modified, derived_pointer)
        if isinstance(derived_parent, list):
            derived_parent[int(derived_key)] = copy.deepcopy(derived_value)
        else:
            if derived_key not in derived_parent:
                raise KeyError(derived_pointer)
            derived_parent[derived_key] = copy.deepcopy(derived_value)
    changed = _changed_paths(observation, modified)
    if pointer not in changed:
        raise ValueError("Intervention did not change the target field")
    if not changed <= allowed:
        raise ValueError(f"Undeclared intervention changes: {sorted(changed - allowed)}")
    return modified, sorted(changed)


def bbox_iou(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != 4 or len(right) != 4:
        raise ValueError("Boxes must be x, y, width, height")
    lx, ly, lw, lh = map(float, left)
    rx, ry, rw, rh = map(float, right)
    if min(lw, lh, rw, rh) <= 0:
        raise ValueError("Box dimensions must be positive")
    x1, y1 = max(lx, rx), max(ly, ry)
    x2, y2 = min(lx + lw, rx + rw), min(ly + lh, ry + rh)
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = lw * lh + rw * rh - intersection
    return intersection / union if union else 0.0


def _crop_dimensions(width: int, height: int, area_ratio: float) -> tuple[int, int]:
    if width < 2 or height < 2 or not 0.0 < area_ratio < 1.0:
        raise ValueError("Invalid image dimensions or crop area ratio")
    scale = math.sqrt(area_ratio)
    return max(1, round(width * scale)), max(1, round(height * scale))


def random_crop_box(
    width: int, height: int, question_id: str, *, seed: int, area_ratio: float = 0.5
) -> list[int]:
    crop_width, crop_height = _crop_dimensions(width, height, area_ratio)
    digest = hashlib.sha256(f"{seed}:{question_id}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    x = rng.randint(0, width - crop_width)
    y = rng.randint(0, height - crop_height)
    return [x, y, crop_width, crop_height]


def mislocalized_crop_box(
    width: int,
    height: int,
    target_boxes: Sequence[Sequence[float]],
    anchor_box: Sequence[float],
    *,
    area_ratio: float = 0.5,
    maximum_target_iou: float = 0.1,
) -> list[int]:
    crop_width, crop_height = _crop_dimensions(width, height, area_ratio)
    ax, ay, aw, ah = map(float, anchor_box)
    center_x, center_y = ax + aw / 2, ay + ah / 2
    x = min(max(0, round(center_x - crop_width / 2)), width - crop_width)
    y = min(max(0, round(center_y - crop_height / 2)), height - crop_height)
    crop = [x, y, crop_width, crop_height]
    if any(bbox_iou(crop, target) >= maximum_target_iou for target in target_boxes):
        raise ValueError("No mislocalized crop at this anchor satisfies target IoU")
    return crop


def validate_crop_box(
    crop: Sequence[float],
    width: int,
    height: int,
    *,
    area_ratio: float = 0.5,
    target_boxes: Sequence[Sequence[float]] | None = None,
    maximum_target_iou: float = 0.1,
) -> None:
    if len(crop) != 4:
        raise ValueError("Crop must be x, y, width, height")
    x, y, crop_width, crop_height = map(float, crop)
    if x < 0 or y < 0 or x + crop_width > width or y + crop_height > height:
        raise ValueError("Crop exceeds image bounds")
    expected_width, expected_height = _crop_dimensions(width, height, area_ratio)
    if [crop_width, crop_height] != [float(expected_width), float(expected_height)]:
        raise ValueError("Crop dimensions differ from the frozen area and aspect ratio")
    if any(bbox_iou(crop, target) >= maximum_target_iou for target in target_boxes or []):
        raise ValueError("Crop violates the target IoU constraint")
