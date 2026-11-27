"""R1 Executable Semantic State and Deterministic GQA Executor.

Provides an auditable, answer-free structured state representation and
deterministic program executor for GQA E9 experiments.  Every intermediate
operation records referenced object IDs, provenance fields, explicit negation
basis (``explicit_negation`` vs ``closed_world`` vs ``missing_evidence``), and
a typed execution status (``executed``, ``insufficient_evidence``,
``unexecutable``, or ``ambiguous``) so callers can separate execution failures
from VLM fallback behavior.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

_EXPLICIT_ID_RE = re.compile(r"^(.*?)\s*\(([^()]*)\)\s*$")

# Deterministic attribute-type vocabularies used ONLY to disambiguate untyped
# attribute lists (e.g., GQA scene-graph attribute arrays) during ``query``;
# never consulted to invent missing attributes or read gold answers.
ATTRIBUTE_LEXICONS: dict[str, frozenset[str]] = {
    "color": frozenset({
        "beige", "black", "blond", "blonde", "blue", "brown", "cream", "dark",
        "gold", "gray", "green", "grey", "khaki", "light blue", "light brown",
        "maroon", "orange", "pink", "purple", "red", "silver", "tan", "teal",
        "turquoise", "white", "yellow",
    }),
    "shape": frozenset({
        "circular", "curved", "cylindrical", "flat", "hexagonal", "octagonal",
        "oval", "rectangular", "round", "square", "triangular",
    }),
    "material": frozenset({
        "brick", "cardboard", "ceramic", "concrete", "cotton", "denim", "fabric",
        "glass", "granite", "leather", "marble", "metal", "paper", "plastic",
        "porcelain", "rubber", "silk", "steel", "stone", "straw", "wood",
        "wooden", "wool",
    }),
    "pose": frozenset({
        "bending", "crouching", "jumping", "kneeling", "lying", "running",
        "sitting", "standing", "walking",
    }),
    "size": frozenset({
        "big", "giant", "huge", "large", "little", "long", "short", "small",
        "tall", "tiny",
    }),
    "pattern": frozenset({
        "checkered", "dotted", "floral", "plaid", "plain", "polka dotted",
        "solid", "spotted", "striped",
    }),
    "age": frozenset({"elderly", "little", "old", "young"}),
    "gender": frozenset({"female", "male"}),
}


@dataclass(frozen=True)
class SemanticObject:
    """Single object node in an executable semantic state."""

    object_id: str
    name: str
    attributes: tuple[str, ...] = ()
    typed_attributes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    relations: tuple[dict[str, str], ...] = ()
    bbox: tuple[float, float, float, float] | None = None  # (x, y, w, h)
    source_step_ids: tuple[str, ...] = ()
    field_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class SemanticState:
    """Structured visual-evidence state consumed by the deterministic executor."""

    objects: dict[str, SemanticObject]
    width: float | None = None
    height: float | None = None
    closed_world: bool = False
    source_kind: str = "unknown"  # "oracle_evidence" | "raw_tool_observation"
    source_sha256: str | None = None


@dataclass
class ExecutionResult:
    """Auditable output of running a semantic program over a ``SemanticState``."""

    status: str  # "executed" | "insufficient_evidence" | "unexecutable" | "ambiguous"
    answer: str | None
    fallback_reason: str | None = None
    negation_basis: str | None = None  # "explicit_negation" | "closed_world" | "missing_evidence" | None
    evidence_refs: list[str] = field(default_factory=list)
    terminal_operation: str | None = None
    terminal_object_ids: list[str] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "answer": self.answer,
            "fallback_reason": self.fallback_reason,
            "negation_basis": self.negation_basis,
            "evidence_refs": list(self.evidence_refs),
            "terminal_operation": self.terminal_operation,
            "terminal_object_ids": list(self.terminal_object_ids),
            "trace": list(self.trace),
        }


def _split_explicit_id(argument: str) -> tuple[str, str | None]:
    match = _EXPLICIT_ID_RE.match(argument)
    if match is None:
        return argument.strip(), None
    label = match.group(1).strip()
    object_id = match.group(2).strip()
    return label, (object_id or None)


def _norm(text: Any) -> str:
    return " ".join(str(text or "").strip().lower().split())


def state_from_oracle_evidence(
    evidence: Mapping[str, Any],
    *,
    closed_world: bool = False,
    image_width: float | None = None,
    image_height: float | None = None,
) -> SemanticState:
    """Build a ``SemanticState`` from an E6 ``evidence.jsonl`` record.

    Note: ``closed_world`` defaults to ``False`` so missing edges or objects
    are surfaced as ``missing_evidence`` unless the caller explicitly opts into
    closed-world evaluation for diagnostic upper-bound arms.
    """
    edges_by_source: dict[str, list[dict[str, str]]] = {}
    for edge in evidence.get("edges") or []:
        if not isinstance(edge, Mapping):
            continue
        src = str(edge.get("source") or "").strip()
        rel = str(edge.get("relation") or edge.get("name") or "").strip()
        tgt = str(edge.get("target") or edge.get("object") or "").strip()
        if src and rel and tgt:
            edges_by_source.setdefault(src, []).append({"name": rel, "object": tgt})

    # Recover scene width/height from operations if present
    width = image_width
    height = image_height
    if width is None or height is None:
        for op in evidence.get("operations") or []:
            if not isinstance(op, Mapping):
                continue
            scene = op.get("scene")
            if isinstance(scene, Mapping):
                if width is None and scene.get("width") is not None:
                    width = float(scene["width"])
                if height is None and scene.get("height") is not None:
                    height = float(scene["height"])

    objects: dict[str, SemanticObject] = {}
    max_x = 0.0
    max_y = 0.0
    for node in evidence.get("nodes") or []:
        if not isinstance(node, Mapping):
            continue
        oid = str(node.get("object_id") or "").strip()
        name = str(node.get("name") or "").strip()
        if not oid or not name:
            continue
        attrs = tuple(sorted({_norm(a) for a in (node.get("attributes") or []) if _norm(a)}))
        bbox: tuple[float, float, float, float] | None = None
        if all(node.get(k) is not None for k in ("x", "y", "w", "h")):
            try:
                x, y, w, h = float(node["x"]), float(node["y"]), float(node["w"]), float(node["h"])
                bbox = (x, y, w, h)
                max_x = max(max_x, x + w)
                max_y = max(max_y, y + h)
            except (TypeError, ValueError):
                bbox = None
        objects[oid] = SemanticObject(
            object_id=oid,
            name=name,
            attributes=attrs,
            relations=tuple(edges_by_source.get(oid, [])),
            bbox=bbox,
            source_step_ids=("oracle_evidence",),
            field_paths=(f"/nodes/{oid}",),
        )

    return SemanticState(
        objects=objects,
        width=width if width is not None else (max_x if max_x > 0 else None),
        height=height if height is not None else (max_y if max_y > 0 else None),
        closed_world=closed_world,
        source_kind="oracle_evidence",
        source_sha256=evidence.get("evidence_sha256"),
    )


def state_from_raw_observation(observation: Mapping[str, Any]) -> SemanticState:
    """Build an open-world ``SemanticState`` from an E10 ``observations.jsonl`` record.

    Strictly uses only deterministic provenance-backed fields emitted by real
    tools (``mentions``, ``attributes``, ``relations``, ``detections``). Never
    invents missing attributes or edges, and always sets ``closed_world=False``.
    """
    objects_by_name: dict[str, dict[str, Any]] = {}

    def _ensure_obj(name: str, step_id: str, fpath: str) -> dict[str, Any]:
        key = _norm(name)
        entry = objects_by_name.setdefault(
            key,
            {
                "object_id": f"raw:{key}",
                "name": key,
                "attributes": set(),
                "typed_attributes": {},
                "relations": [],
                "bbox": None,
                "source_step_ids": set(),
                "field_paths": set(),
            },
        )
        if step_id:
            entry["source_step_ids"].add(step_id)
        if fpath:
            entry["field_paths"].add(fpath)
        return entry

    # First pass: pair split detection fields (/steps/S/detections/I/label + bbox_xywh_normalized_1000)
    det_labels: dict[tuple[str, str], tuple[str, str, str]] = {}
    det_boxes: dict[tuple[str, str], tuple[float, float, float, float]] = {}
    for field_rec in observation.get("fields") or []:
        if not isinstance(field_rec, Mapping):
            continue
        fpath = str(field_rec.get("field_path") or "")
        step_id = str(field_rec.get("source_step_id") or "")
        value = field_rec.get("value")
        m_det = re.match(r"^/steps/([^/]+)/detections/([^/]+)/(label|bbox_xywh_normalized_1000)$", fpath)
        if m_det:
            key_det = (m_det.group(1), m_det.group(2))
            if m_det.group(3) == "label" and isinstance(value, str) and value.strip():
                det_labels[key_det] = (value.strip(), step_id, fpath)
            elif m_det.group(3) == "bbox_xywh_normalized_1000" and isinstance(value, Sequence) and len(value) == 4:
                try:
                    x, y, w, h = (float(v) for v in value)
                    det_boxes[key_det] = (x, y, w, h)
                except (TypeError, ValueError):
                    pass

    for key_det, (label, step_id, fpath) in det_labels.items():
        entry = _ensure_obj(label, step_id, fpath)
        if key_det in det_boxes and entry["bbox"] is None:
            entry["bbox"] = det_boxes[key_det]

    for field_rec in observation.get("fields") or []:
        if not isinstance(field_rec, Mapping):
            continue
        fpath = str(field_rec.get("field_path") or "")
        step_id = str(field_rec.get("source_step_id") or "")
        value = field_rec.get("value")

        if "/mentions/" in fpath and isinstance(value, str) and value.strip():
            _ensure_obj(value, step_id, fpath)
        elif "/detections/" in fpath and isinstance(value, Mapping):
            label = str(value.get("label") or value.get("name") or "").strip()
            if label:
                entry = _ensure_obj(label, step_id, fpath)
                bbox = value.get("bbox")
                if isinstance(bbox, Sequence) and len(bbox) == 4 and entry["bbox"] is None:
                    try:
                        x1, y1, x2, y2 = (float(v) for v in bbox)
                        entry["bbox"] = (x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1))
                    except (TypeError, ValueError):
                        pass
        elif "/attributes/" in fpath and isinstance(value, Mapping):
            obj_name = str(value.get("object") or "").strip()
            attr_type = _norm(value.get("attribute") or "")
            attr_val = _norm(value.get("value") or "")
            if obj_name and attr_val:
                entry = _ensure_obj(obj_name, step_id, fpath)
                entry["attributes"].add(attr_val)
                if attr_type:
                    entry["typed_attributes"].setdefault(attr_type, set()).add(attr_val)
        elif "/relations/" in fpath and isinstance(value, Mapping):
            subj = str(value.get("subject") or value.get("source") or "").strip()
            rel = _norm(value.get("relation") or value.get("name") or "")
            obj = str(value.get("object") or value.get("target") or "").strip()
            if subj and rel and obj:
                src_entry = _ensure_obj(subj, step_id, fpath)
                tgt_entry = _ensure_obj(obj, step_id, fpath)
                src_entry["relations"].append({"name": rel, "object": tgt_entry["object_id"]})

    objects: dict[str, SemanticObject] = {}
    for entry in objects_by_name.values():
        oid = entry["object_id"]
        objects[oid] = SemanticObject(
            object_id=oid,
            name=entry["name"],
            attributes=tuple(sorted(entry["attributes"])),
            typed_attributes={
                k: tuple(sorted(v)) for k, v in entry["typed_attributes"].items()
            },
            relations=tuple(entry["relations"]),
            bbox=entry["bbox"],
            source_step_ids=tuple(sorted(entry["source_step_ids"])),
            field_paths=tuple(sorted(entry["field_paths"])),
        )

    return SemanticState(
        objects=objects,
        width=1000.0 if any(o.bbox is not None for o in objects.values()) else None,
        height=1000.0 if any(o.bbox is not None for o in objects.values()) else None,
        closed_world=False,
        source_kind="raw_tool_observation",
        source_sha256=observation.get("source_trajectory_sha256"),
    )


def _object_position(obj: SemanticObject, axis: str, state: SemanticState) -> str | None:
    if obj.bbox is None:
        return None
    x, y, w, h = obj.bbox
    if axis == "hposition":
        if state.width is None or state.width <= 0:
            return None
        return "left" if (x + w / 2.0) < (state.width / 2.0) else "right"
    if axis == "vposition":
        if state.height is None or state.height <= 0:
            return None
        return "top" if (y + h / 2.0) < (state.height / 2.0) else "bottom"
    return None


def _get_attribute_values(
    obj: SemanticObject,
    attribute: str,
    state: SemanticState,
) -> set[str]:
    attr = _norm(attribute)
    if attr == "name":
        return {_norm(obj.name)} if obj.name else set()
    if attr in {"hposition", "vposition"}:
        pos = _object_position(obj, attr, state)
        return {pos} if pos is not None else set()
    if attr in obj.typed_attributes:
        return set(obj.typed_attributes[attr])
    if attr in {"attr", "attribute"}:
        return set(obj.attributes)
    lexicon = ATTRIBUTE_LEXICONS.get(attr)
    if lexicon is not None and obj.attributes:
        return {val for val in obj.attributes if val in lexicon}
    return set()


def _match_attribute(
    obj: SemanticObject,
    attribute: str,
    argument: str,
    state: SemanticState,
) -> tuple[bool | None, str | None]:
    """Return ``(matched, negation_basis)``; ``None`` means insufficient evidence."""
    raw_arg = argument.strip()
    negate = raw_arg.startswith("not(") and raw_arg.endswith(")")
    expected = _norm(raw_arg[4:-1] if negate else raw_arg)
    if not expected:
        return None, "missing_evidence"

    attr = _norm(attribute)
    values = _get_attribute_values(obj, attr, state)
    # Fall back to untyped attribute list membership when filtering/verifying
    if not values and obj.attributes and attr not in {"hposition", "vposition", "name"}:
        values = set(obj.attributes)

    if not values:
        if state.closed_world:
            return (True if negate else False), "closed_world"
        return None, "missing_evidence"

    direct_hit = expected in values
    if negate:
        return (not direct_hit), "explicit_negation"
    return direct_hit, None


def _has_relation(
    state: SemanticState,
    source_id: str,
    relation: str,
    target_id: str,
) -> bool:
    obj = state.objects.get(source_id)
    if obj is None or target_id not in state.objects:
        return False
    target_rel = _norm(relation)
    return any(
        _norm(edge.get("name")) == target_rel and str(edge.get("object")) == target_id
        for edge in obj.relations
    )


def _select_objects(state: SemanticState, argument: str) -> tuple[set[str] | None, str | None]:
    label, explicit_id = _split_explicit_id(argument)
    norm_label = _norm(label)
    if norm_label == "scene":
        return None, "scene_level_select_unexecutable"
    if explicit_id is not None and explicit_id != "-":
        if explicit_id in state.objects:
            return {explicit_id}, None
        return set(), None
    if norm_label == "_":
        return set(state.objects.keys()), None
    matched = {
        oid
        for oid, obj in state.objects.items()
        if _norm(obj.name) == norm_label
    }
    return matched, None


def _kleene_and(values: Sequence[bool | None]) -> bool | None:
    if any(v is False for v in values):
        return False
    if all(v is True for v in values):
        return True
    return None


def _kleene_or(values: Sequence[bool | None]) -> bool | None:
    if any(v is True for v in values):
        return True
    if all(v is False for v in values):
        return False
    return None


def execute_semantic_program(
    state: SemanticState,
    program: Sequence[Mapping[str, Any]],
) -> ExecutionResult:
    """Execute a GQA-style semantic program deterministically over ``SemanticState``."""
    if not program:
        return ExecutionResult(
            status="unexecutable",
            answer=None,
            fallback_reason="empty_program",
        )
    if not state.objects:
        return ExecutionResult(
            status="insufficient_evidence",
            answer=None,
            fallback_reason="empty_semantic_state",
            negation_basis="missing_evidence",
        )

    obj_outputs: list[set[str]] = []
    bool_outputs: list[bool | None] = []
    ans_outputs: list[str | None] = []
    trace: list[dict[str, Any]] = []
    evidence_refs: set[str] = set()
    negation_basis: str | None = None

    def _cite(oids: Sequence[str]) -> None:
        for oid in oids:
            obj = state.objects.get(oid)
            if obj is not None:
                evidence_refs.add(oid)
                evidence_refs.update(obj.field_paths)

    for idx, raw_op in enumerate(program):
        if not isinstance(raw_op, Mapping):
            return ExecutionResult(
                status="unexecutable",
                answer=None,
                fallback_reason=f"malformed_operation_{idx}",
                trace=trace,
            )
        op_name = _norm(raw_op.get("operation"))
        argument = str(raw_op.get("argument") or "").strip()
        deps = list(raw_op.get("dependencies") or [])
        if any(not isinstance(d, int) or d < 0 or d >= idx for d in deps):
            return ExecutionResult(
                status="unexecutable",
                answer=None,
                fallback_reason=f"invalid_dependencies_{idx}",
                trace=trace,
            )

        current: set[str] = set().union(*(obj_outputs[d] for d in deps)) if deps else set()
        step_bool: bool | None = None
        step_ans: str | None = None
        step_status = "ok"

        if op_name == "select":
            selected, err = _select_objects(state, argument)
            if err is not None or selected is None:
                return ExecutionResult(
                    status="unexecutable",
                    answer=None,
                    fallback_reason=err or "select_failed",
                    evidence_refs=sorted(evidence_refs),
                    terminal_operation=op_name,
                    trace=trace,
                )
            current = selected
            _cite(sorted(current))

        elif op_name.startswith("filter "):
            attr = op_name[len("filter "):].strip()
            kept: set[str] = set()
            had_unknown = False
            for oid in sorted(current):
                matched, basis = _match_attribute(state.objects[oid], attr, argument, state)
                if basis is not None:
                    negation_basis = basis
                if matched is True:
                    kept.add(oid)
                elif matched is None:
                    had_unknown = True
            current = kept
            _cite(sorted(current))
            if not current and had_unknown:
                step_status = "insufficient_evidence"

        elif op_name in {"relate", "verify rel"}:
            rel_arg, explicit_id = _split_explicit_id(argument)
            parts = [p.strip() for p in rel_arg.split(",")]
            if len(parts) != 3 or not parts[1] or parts[2] not in {"s", "o"}:
                return ExecutionResult(
                    status="unexecutable",
                    answer=None,
                    fallback_reason=f"invalid_relate_argument:{argument}",
                    evidence_refs=sorted(evidence_refs),
                    terminal_operation=op_name,
                    trace=trace,
                )
            target_label, relation, direction = parts
            candidates = (
                {explicit_id}
                if explicit_id not in {None, "-"}
                else set(state.objects.keys())
            )
            related: set[str] = set()
            for anchor in sorted(current):
                for tgt in sorted(candidates):
                    if tgt == anchor or tgt not in state.objects:
                        continue
                    if explicit_id in {None, "-"} and _norm(target_label) != "_":
                        if _norm(state.objects[tgt].name) != _norm(target_label):
                            continue
                    src, dst = (tgt, anchor) if direction == "s" else (anchor, tgt)
                    if _has_relation(state, src, relation, dst):
                        related.add(tgt)
            _cite(sorted(current | related))
            if op_name == "verify rel":
                if related:
                    step_bool = True
                    step_ans = "yes"
                elif state.closed_world:
                    step_bool = False
                    step_ans = "no"
                    negation_basis = "closed_world"
                else:
                    step_bool = None
                    step_status = "insufficient_evidence"
                    negation_basis = "missing_evidence"
            else:
                current = related

        elif op_name == "exist":
            _cite(sorted(current))
            if current:
                step_bool = True
                step_ans = "yes"
            elif state.closed_world:
                step_bool = False
                step_ans = "no"
                negation_basis = "closed_world"
            else:
                step_bool = None
                step_status = "insufficient_evidence"
                negation_basis = "missing_evidence"

        elif op_name.startswith("verify "):
            attr = op_name[len("verify "):].strip()
            _cite(sorted(current))
            if not current:
                if state.closed_world:
                    step_bool = False
                    step_ans = "no"
                    negation_basis = "closed_world"
                else:
                    step_bool = None
                    step_status = "insufficient_evidence"
                    negation_basis = "missing_evidence"
            else:
                results = [
                    _match_attribute(state.objects[oid], attr, argument, state)
                    for oid in sorted(current)
                ]
                flags = [r[0] for r in results]
                for _, basis in results:
                    if basis is not None:
                        negation_basis = basis
                if any(f is True for f in flags):
                    step_bool = True
                    step_ans = "yes"
                elif all(f is False for f in flags):
                    step_bool = False
                    step_ans = "no"
                else:
                    step_bool = None
                    step_status = "insufficient_evidence"
                    negation_basis = "missing_evidence"

        elif op_name == "query":
            _cite(sorted(current))
            if not current:
                step_status = "insufficient_evidence"
                negation_basis = "missing_evidence"
            else:
                values: set[str] = set()
                for oid in sorted(current):
                    values.update(_get_attribute_values(state.objects[oid], argument, state))
                if len(values) == 1:
                    step_ans = next(iter(values))
                elif len(values) > 1:
                    step_status = "ambiguous"
                else:
                    step_status = "insufficient_evidence"
                    negation_basis = "missing_evidence"

        elif op_name.startswith("choose "):
            attr = op_name[len("choose "):].strip()
            options = [_norm(opt) for opt in argument.split("|") if _norm(opt)]
            _cite(sorted(current))
            if not options:
                return ExecutionResult(
                    status="unexecutable",
                    answer=None,
                    fallback_reason=f"empty_choose_options:{argument}",
                    evidence_refs=sorted(evidence_refs),
                    terminal_operation=op_name,
                    trace=trace,
                )
            if not current:
                step_status = "insufficient_evidence"
                negation_basis = "missing_evidence"
            else:
                values = set()
                for oid in sorted(current):
                    values.update(_get_attribute_values(state.objects[oid], attr, state))
                    if not values and attr not in {"hposition", "vposition", "name"}:
                        values.update(state.objects[oid].attributes)
                hits = [opt for opt in options if opt in values]
                if len(hits) == 1:
                    step_ans = hits[0]
                elif len(hits) > 1:
                    step_status = "ambiguous"
                else:
                    step_status = "insufficient_evidence"
                    negation_basis = "missing_evidence"

        elif op_name in {"and", "or"}:
            dep_bools = [bool_outputs[d] for d in deps]
            combined = _kleene_and(dep_bools) if op_name == "and" else _kleene_or(dep_bools)
            step_bool = combined
            if combined is True:
                step_ans = "yes"
            elif combined is False:
                step_ans = "no"
            else:
                step_status = "insufficient_evidence"
                negation_basis = "missing_evidence"

        elif op_name.startswith("same ") or op_name.startswith("different "):
            is_same = op_name.startswith("same ")
            attr = op_name.split(" ", 1)[1].strip()
            if len(deps) == 2:
                left_ids = sorted(obj_outputs[deps[0]])
                right_ids = sorted(obj_outputs[deps[1]])
            else:
                all_ids = sorted(current)
                left_ids = all_ids[:1]
                right_ids = all_ids[1:2]
            _cite(left_ids + right_ids)
            if not left_ids or not right_ids:
                step_status = "insufficient_evidence"
                negation_basis = "missing_evidence"
            else:
                left_vals = set().union(*(_get_attribute_values(state.objects[i], attr, state) for i in left_ids))
                right_vals = set().union(*(_get_attribute_values(state.objects[i], attr, state) for i in right_ids))
                if not left_vals or not right_vals:
                    step_status = "insufficient_evidence"
                    negation_basis = "missing_evidence"
                else:
                    equal = bool(left_vals & right_vals)
                    matched = equal if is_same else (not equal)
                    step_bool = matched
                    step_ans = "yes" if matched else "no"

        elif op_name == "count":
            _cite(sorted(current))
            if state.closed_world or current:
                step_ans = str(len(current))
            else:
                step_status = "insufficient_evidence"
                negation_basis = "missing_evidence"

        else:
            return ExecutionResult(
                status="unexecutable",
                answer=None,
                fallback_reason=f"unsupported_operation:{op_name}",
                evidence_refs=sorted(evidence_refs),
                terminal_operation=op_name,
                trace=trace,
            )

        obj_outputs.append(set(current))
        bool_outputs.append(step_bool)
        ans_outputs.append(step_ans)
        trace.append({
            "operation_index": idx,
            "operation": op_name,
            "argument": argument,
            "dependencies": deps,
            "object_ids": sorted(current),
            "answer": step_ans,
            "status": step_status,
        })

    final_trace = trace[-1]
    final_ans = ans_outputs[-1]
    final_op = final_trace["operation"]
    if final_ans is not None:
        return ExecutionResult(
            status="executed",
            answer=final_ans,
            negation_basis=negation_basis,
            evidence_refs=sorted(evidence_refs),
            terminal_operation=final_op,
            terminal_object_ids=sorted(obj_outputs[-1]),
            trace=trace,
        )

    final_status = final_trace["status"]
    if final_status not in {"insufficient_evidence", "ambiguous"}:
        final_status = "insufficient_evidence"
    return ExecutionResult(
        status=final_status,
        answer=None,
        fallback_reason=f"{final_status}_at_{final_op}",
        negation_basis=negation_basis or "missing_evidence",
        evidence_refs=sorted(evidence_refs),
        terminal_operation=final_op,
        terminal_object_ids=sorted(obj_outputs[-1]),
        trace=trace,
    )
