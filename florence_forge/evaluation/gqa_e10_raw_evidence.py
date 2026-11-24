"""Raw-faithful structured views and semantic coverage audits for GQA E10.

Only frozen tool outputs and answer-free question programs are read.  Scene
graphs and gold answers are never accepted by this module.  Sparse coverage is
reported explicitly; missing text is never promoted to a negative fact.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .gqa_e10_semantics import canonical_hash, validate_observation_provenance

_LOC_GROUP = re.compile(r"((?:<loc\d{4}>){4})")
_LOC_VALUE = re.compile(r"<loc(\d{4})>")
_SENTENCE = re.compile(r"[^.!?]+[.!?]?")
_COLOR_VALUES = (
    "black", "blue", "brown", "cyan", "gold", "gray", "green", "grey",
    "magenta", "orange", "pink", "purple", "red", "silver", "tan",
    "violet", "white", "yellow",
)
_COLOR_PATTERN = "|".join(_COLOR_VALUES)
_RELATIONS = {
    "on": ("on top of", "on"),
    "under": ("under",),
    "near": ("near",),
    "behind": ("behind",),
    "in front of": ("in front of",),
    "left of": ("left of", "to the left of"),
    "right of": ("right of", "to the right of"),
    "wearing": ("wearing",),
    "holding": ("holding",),
    "riding": ("riding",),
    "in": ("in",),
}
_ALLOWED_PARSERS = {
    "florence_loc_v1",
    "caption_sentence_v1",
    "caption_exact_mention_v1",
    "caption_typed_color_v1",
    "caption_exact_relation_v1",
}


def _field(
    pointer: str,
    value: Any,
    step_id: int,
    attempt: int,
    raw: str,
    locator: Mapping[str, Any],
    provenance_type: str,
    parser_id: str | None = None,
) -> dict[str, Any]:
    record = {
        "field_path": pointer,
        "value": value,
        "source_step_id": str(step_id),
        "source_attempt": attempt,
        "raw_output_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "raw_span_or_box": dict(locator),
        "provenance_type": provenance_type,
    }
    if parser_id is not None:
        record["parser_id"] = parser_id
    return record


def _parse_detection(raw: str, step_id: int, attempt: int) -> list[dict[str, Any]]:
    fields = []
    for detection_index, match in enumerate(_LOC_GROUP.finditer(raw)):
        values = [int(value) for value in _LOC_VALUE.findall(match.group(1))]
        if len(values) != 4:
            continue
        label_start = match.end()
        label_end = raw.find(";", label_start)
        if label_end < 0:
            label_end = len(raw)
        while label_start < label_end and raw[label_start].isspace():
            label_start += 1
        while label_end > label_start and raw[label_end - 1].isspace():
            label_end -= 1
        label = raw[label_start:label_end]
        if not label:
            continue
        x1, y1, x2, y2 = [int(value * 1000 / 1024) for value in values]
        fields.append(_field(
            f"/steps/{step_id}/detections/{detection_index}/label",
            label, step_id, attempt, raw,
            {"start": label_start, "end": label_end}, "verbatim",
        ))
        fields.append(_field(
            f"/steps/{step_id}/detections/{detection_index}/bbox_xywh_normalized_1000",
            [x1, y1, max(0, x2 - x1), max(0, y2 - y1)],
            step_id, attempt, raw,
            {"start": match.start(1), "end": match.end(1)},
            "deterministic_parse", "florence_loc_v1",
        ))
    return fields


def _split_explicit_id(argument: str) -> tuple[str, str | None]:
    match = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", argument)
    if not match:
        return argument.strip(), None
    return match.group(1).strip(), match.group(2).strip()


def _program_labels(program: Sequence[Mapping[str, Any]]) -> set[str]:
    labels = set()
    for operation in program:
        name = str(operation.get("operation") or "").lower()
        argument = str(operation.get("argument") or "")
        if name == "select":
            label, _ = _split_explicit_id(argument)
            if label not in {"", "scene", "_"}:
                labels.add(label)
        elif name in {"relate", "verify rel"}:
            relation_argument, _ = _split_explicit_id(argument)
            label = relation_argument.split(",")[0].strip()
            if label not in {"", "_"}:
                labels.add(label)
    return labels


def _mention_pattern(label: str) -> re.Pattern[str]:
    plural = "" if label.lower().endswith("s") else "(?:s)?"
    return re.compile(rf"\b{re.escape(label)}{plural}\b", re.IGNORECASE)


def _parse_caption(
    raw: str, step_id: int, attempt: int, labels: set[str]
) -> list[dict[str, Any]]:
    fields = []
    seen: set[tuple[str, str, int, int]] = set()
    path_counts: Counter[str] = Counter()

    def add(pointer: str, value: Any, start: int, end: int, parser: str) -> None:
        key = (pointer, json.dumps(value, sort_keys=True), start, end)
        if key in seen:
            return
        seen.add(key)
        occurrence = path_counts[pointer]
        path_counts[pointer] += 1
        fields.append(_field(
            f"{pointer}/{occurrence}", value, step_id, attempt, raw,
            {"start": start, "end": end}, "deterministic_parse", parser,
        ))

    for sentence_index, sentence_match in enumerate(_SENTENCE.finditer(raw)):
        sentence = sentence_match.group(0)
        if not sentence.strip():
            continue
        stripped = sentence.strip()
        start = sentence_match.start() + sentence.index(stripped)
        fields.append(_field(
            f"/steps/{step_id}/sentences/{sentence_index}/text", stripped,
            step_id, attempt, raw, {"start": start, "end": start + len(stripped)},
            "verbatim",
        ))
        offset = sentence_match.start()
        for label in sorted(labels):
            mention = _mention_pattern(label)
            for match in mention.finditer(sentence):
                add(
                    f"/steps/{step_id}/mentions/{label}",
                    label, offset + match.start(), offset + match.end(),
                    "caption_exact_mention_v1",
                )
            color_prefix = re.compile(
                rf"\b(?P<value>{_COLOR_PATTERN})\s+(?:color\s+)?(?P<object>{re.escape(label)})\b",
                re.IGNORECASE,
            )
            for match in color_prefix.finditer(sentence):
                add(
                    f"/steps/{step_id}/attributes/{label}/color",
                    {"object": label, "attribute": "color", "value": match.group("value").lower()},
                    offset + match.start(), offset + match.end(), "caption_typed_color_v1",
                )
            color_postfix = re.compile(
                rf"\b{re.escape(label)}\s+(?:is|was|looks|looked|appears|appeared)"
                rf"(?:\s+(?:hazy|very|slightly|quite|and|to|be)){{0,5}}?\s+(?P<value>{_COLOR_PATTERN})\b",
                re.IGNORECASE,
            )
            for match in color_postfix.finditer(sentence):
                add(
                    f"/steps/{step_id}/attributes/{label}/color",
                    {"object": label, "attribute": "color", "value": match.group("value").lower()},
                    offset + match.start(), offset + match.end(), "caption_typed_color_v1",
                )
        for source in sorted(labels):
            for target in sorted(labels):
                if source == target:
                    continue
                for relation, aliases in _RELATIONS.items():
                    alias_pattern = "|".join(re.escape(alias) for alias in aliases)
                    pattern = re.compile(
                        rf"\b{re.escape(source)}\b(?:\s+\w+){{0,2}}?\s+(?P<relation>{alias_pattern})\s+"
                        rf"(?:the\s+|a\s+|an\s+)?(?P<target>{re.escape(target)})\b",
                        re.IGNORECASE,
                    )
                    for match in pattern.finditer(sentence):
                        add(
                            f"/steps/{step_id}/relations/{source}/{relation}/{target}",
                            {"source": source, "relation": relation, "target": target},
                            offset + match.start(), offset + match.end(),
                            "caption_exact_relation_v1",
                        )
    return fields


def build_raw_faithful_observation(
    prediction: Mapping[str, Any], question: Mapping[str, Any]
) -> dict[str, Any]:
    """Convert one frozen trajectory without reading answer or scene-graph data."""
    program = question.get("semantic")
    if not isinstance(program, Sequence) or isinstance(program, (str, bytes)):
        raise ValueError("Question requires a semantic program")
    result = prediction.get("result") or {}
    steps = result.get("steps") or prediction.get("trajectory") or []
    labels = _program_labels(program)
    fields: list[dict[str, Any]] = []
    raw_outputs: dict[str, str] = {}
    for step_id, step in enumerate(steps):
        raw = str(step.get("raw_output") or "")
        raw_outputs[str(step_id)] = raw
        attempt = int(step.get("attempts") or 1)
        task_name = str(step.get("tool_call", {}).get("task_name") or step.get("task_name") or "")
        if task_name in {"OD", "GROUNDING", "PHRASE_GROUNDING", "DETECTION"}:
            fields.extend(_parse_detection(raw, step_id, attempt))
        elif "CAPTION" in task_name or step.get("intent") in {"describe", "caption"}:
            fields.extend(_parse_caption(raw, step_id, attempt, labels))
        elif raw:
            fields.append(_field(
                f"/steps/{step_id}/raw_text", raw, step_id, attempt, raw,
                {"start": 0, "end": len(raw)}, "verbatim",
            ))
    comparison_mode = str(prediction.get("comparison_mode") or prediction.get("mode") or "")
    strategy = "agentic_retry" if "agentic" in comparison_mode else "fixed_retry"
    observation = {
        "schema_version": 1,
        "question_id": str(prediction["question_id"]),
        "image_id": str(prediction["image_id"]),
        "strategy": strategy,
        "source_trajectory_sha256": canonical_hash(steps),
        "source_error": prediction.get("error"),
        "fields": fields,
        "raw_outputs": raw_outputs,
        "input_policy": {
            "source": "frozen_raw_tool_outputs_only",
            "gold_answer_used": False,
            "scene_graph_used": False,
            "new_visual_facts_added": False,
            "missing_means_negative": False,
        },
    }
    validate_observation_provenance(
        observation, raw_outputs, allowed_parsers=_ALLOWED_PARSERS
    )
    return observation


def _semantic_indexes(fields: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    mentions = set()
    attributes = []
    relations = []
    for field in fields:
        path = str(field["field_path"])
        value = field["value"]
        if "/mentions/" in path:
            mentions.add(str(value))
        elif "/attributes/" in path and isinstance(value, Mapping):
            attributes.append(value)
        elif "/relations/" in path and isinstance(value, Mapping):
            relations.append(value)
        elif path.endswith("/label"):
            mentions.add(str(value))
    return {"mentions": mentions, "attributes": attributes, "relations": relations}


def audit_program_coverage(
    observation: Mapping[str, Any], program: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Audit positive evidence availability, never truth or model accuracy."""
    indexes = _semantic_indexes(observation["fields"])
    operations = []
    available: list[bool] = []
    contexts: list[set[str]] = []
    for index, operation in enumerate(program):
        name = str(operation.get("operation") or "").lower()
        argument = str(operation.get("argument") or "").strip()
        dependencies = operation.get("dependencies", [])
        context = set().union(*(contexts[value] for value in dependencies)) if dependencies else set()
        dependency_ok = all(available[value] for value in dependencies)
        status = "covered" if dependency_ok else "dependency_missing"
        reason = None if dependency_ok else "upstream_evidence_missing"
        output_context = set(context)

        def attributes_for(attribute: str, value: str | None = None) -> list[Mapping[str, Any]]:
            return [
                item for item in indexes["attributes"]
                if item.get("object") in context and item.get("attribute") == attribute
                and (value is None or item.get("value") == value)
            ]

        if not dependency_ok:
            pass
        elif name == "select":
            label, _ = _split_explicit_id(argument)
            output_context = {label}
            if label == "scene":
                status, reason = "unsupported_operation", "scene_level_select_not_structured"
            elif label not in indexes["mentions"]:
                status, reason = "missing", "object_mention_missing"
        elif name.startswith("filter "):
            attribute = name[len("filter "):].strip()
            if argument.startswith("not("):
                status, reason = "unsupported_negation", "absence_or_negation_not_inferable"
            elif not attributes_for(attribute, argument.lower()):
                status, reason = "missing", "typed_attribute_missing"
        elif name in {"relate", "verify rel"}:
            relation_argument, _ = _split_explicit_id(argument)
            parts = [part.strip() for part in relation_argument.split(",")]
            if len(parts) != 3:
                status, reason = "unsupported_operation", "invalid_relation_argument"
            else:
                target, relation, direction = parts
                matched = any(
                    item.get("relation") == relation
                    and (
                        (direction == "s" and item.get("source") == target and item.get("target") in context)
                        or (direction == "o" and item.get("source") in context and item.get("target") == target)
                    )
                    for item in indexes["relations"]
                )
                if not matched:
                    status, reason = "missing", "directed_relation_missing"
                elif name == "relate":
                    output_context = {target}
        elif name == "query":
            if not attributes_for(argument):
                status, reason = "untyped_attribute", "no_raw_attribute_with_required_type"
        elif name == "exist":
            if not context:
                status, reason = "missing", "empty_positive_evidence_context"
        elif name.startswith("verify "):
            attribute = name[len("verify "):].strip()
            if argument.startswith("not("):
                status, reason = "unsupported_negation", "absence_or_negation_not_inferable"
            elif not attributes_for(attribute, argument.lower()):
                status, reason = "missing", "typed_attribute_missing"
        elif name in {"and", "or"}:
            output_context = set(context)
        else:
            status, reason = "unsupported_operation", "operation_not_supported_by_raw_coverage_audit"
        operations.append({
            "operation_index": index,
            "operation": name,
            "argument": argument,
            "dependencies": list(dependencies),
            "status": status,
            "reason": reason,
            "context_labels": sorted(output_context),
        })
        available.append(status == "covered")
        contexts.append(output_context)
    counts = Counter(operation["status"] for operation in operations)
    return {
        "question_id": observation["question_id"],
        "image_id": observation["image_id"],
        "strategy": observation["strategy"],
        "source_error": observation.get("source_error"),
        "field_count": len(observation["fields"]),
        "mention_count": len(indexes["mentions"]),
        "typed_attribute_count": len(indexes["attributes"]),
        "relation_count": len(indexes["relations"]),
        "operation_count": len(operations),
        "covered_operation_count": counts["covered"],
        "fully_covered": bool(operations) and all(operation["status"] == "covered" for operation in operations),
        "operations": operations,
    }


def build_raw_coverage_dataset(
    predictions: Sequence[Mapping[str, Any]], questions: Mapping[str, Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    observations = []
    audits = []
    for prediction in predictions:
        question_id = str(prediction["question_id"])
        if question_id not in questions:
            raise KeyError(f"Missing question {question_id}")
        observation = build_raw_faithful_observation(prediction, questions[question_id])
        observations.append(observation)
        audits.append(audit_program_coverage(observation, questions[question_id]["semantic"]))
    status_counts = Counter(
        operation["status"] for audit in audits for operation in audit["operations"]
    )
    coverage = {
        "schema_version": 1,
        "scope": "raw_tool_positive_evidence_availability_not_truth_or_accuracy",
        "question_count": len(audits),
        "image_count": len({audit["image_id"] for audit in audits}),
        "operation_count": sum(audit["operation_count"] for audit in audits),
        "covered_operation_count": status_counts["covered"],
        "uncovered_operation_count": len([1 for audit in audits for operation in audit["operations"] if operation["status"] != "covered"]),
        "status_counts": dict(sorted(status_counts.items())),
        "fully_covered_question_count": sum(audit["fully_covered"] for audit in audits),
        "source_error_count": sum(bool(audit["source_error"]) for audit in audits),
        "field_count": sum(audit["field_count"] for audit in audits),
        "typed_attribute_count": sum(audit["typed_attribute_count"] for audit in audits),
        "relation_count": sum(audit["relation_count"] for audit in audits),
        "gold_answer_used": False,
        "scene_graph_used": False,
        "per_question": audits,
    }
    return observations, coverage


def render_raw_coverage_markdown(coverage: Mapping[str, Any]) -> str:
    total = coverage["operation_count"]
    covered = coverage["covered_operation_count"]
    lines = [
        "# GQA E10 原始工具证据结构化与覆盖审计",
        "",
        "> 仅读取冻结工具输出与 answer-free 语义程序；不使用场景图、金标准或模型新调用。覆盖表示正向证据可抽取，不表示语义为真或模型能答对。",
        "",
        f"- 问题／图片：{coverage['question_count']}／{coverage['image_count']}",
        f"- 程序操作：{covered}／{total} 覆盖（{covered / total:.2%}）" if total else "- 程序操作：0",
        f"- 完整覆盖问题：{coverage['fully_covered_question_count']}／{coverage['question_count']}",
        f"- 结构化字段：{coverage['field_count']}；类型化颜色属性：{coverage['typed_attribute_count']}；关系：{coverage['relation_count']}",
        f"- 源执行错误：{coverage['source_error_count']}",
        "",
        "| 状态 | 操作数 |",
        "| --- | ---: |",
    ]
    for status, count in coverage["status_counts"].items():
        lines.append(f"| {status} | {count} |")
    lines.extend([
        "",
        "| Question | Covered / Ops | Fields | Attr | Rel | 完整覆盖 | 主要未覆盖原因 |",
        "| --- | ---: | ---: | ---: | ---: | :---: | --- |",
    ])
    for audit in coverage["per_question"]:
        reasons = sorted({
            f"{operation['operation_index']}:{operation['operation']}={operation['reason']}"
            for operation in audit["operations"] if operation["status"] != "covered"
        })
        lines.append(
            f"| {audit['question_id']} | {audit['covered_operation_count']}／{audit['operation_count']} "
            f"| {audit['field_count']} | {audit['typed_attribute_count']} | {audit['relation_count']} "
            f"| {'yes' if audit['fully_covered'] else 'no'} | {'; '.join(reasons) or '—'} |"
        )
    lines.extend([
        "",
        "缺失字段不等于否定事实；`untyped_attribute` 表示原始工具文本未提供可冻结验证的属性类型。该审计不能替代后续 R1／R2 标签生成与人工有效性检查。",
        "",
    ])
    return "\n".join(lines)


def write_raw_coverage_outputs(
    observations: Sequence[Mapping[str, Any]], coverage: Mapping[str, Any], output: str | Path
) -> None:
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "observations.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in observations),
        encoding="utf-8",
    )
    (destination / "coverage.json").write_text(
        json.dumps(coverage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (destination / "coverage.md").write_text(
        render_raw_coverage_markdown(coverage), encoding="utf-8"
    )
