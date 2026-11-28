"""Active U-Guided Verification for Open-World Three-Valued Semantic Execution.

Turns the open-world ``Unknown`` (``insufficient_evidence``) signal from a
passive fallback trigger into a fine-grained diagnostic pointer:
1. ``extract_evidence_gap`` inspects ``ExecutionResult.trace`` to identify the
   exact missing object, attribute, or directed relation responsible for ``U``.
2. A bounded micro-verification query (at most 1 targeted call) inspects the
   image for that specific missing predicate.
3. ``apply_verification_to_state`` patches the verified fact (or explicit
   negation) into ``SemanticState`` with provenance, and re-executes the
   Kleene K3 program.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .semantic_state import (
    ExecutionResult,
    SemanticObject,
    SemanticState,
    _split_explicit_id,
)


@dataclass(frozen=True)
class EvidenceGap:
    """Structured description of the exact missing fact causing ``U``."""

    gap_type: str  # "missing_object" | "missing_attribute" | "missing_query_attribute" | "missing_relation"
    operation_index: int
    target_label: str
    attribute: str | None = None
    expected_value: str | None = None
    relation: str | None = None
    other_label: str | None = None
    direction: str | None = None
    prompt: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "gap_type": self.gap_type,
            "operation_index": self.operation_index,
            "target_label": self.target_label,
            "attribute": self.attribute,
            "expected_value": self.expected_value,
            "relation": self.relation,
            "other_label": self.other_label,
            "direction": self.direction,
            "prompt": self.prompt,
        }


def _norm(text: Any) -> str:
    return " ".join(str(text or "").strip().lower().split())


def extract_evidence_gap(
    exec_result: ExecutionResult,
    program: Sequence[Mapping[str, Any]],
    state: SemanticState,
) -> EvidenceGap | None:
    """Identify the first actionable missing-evidence gap in ``exec_result.trace``."""
    if exec_result.status != "insufficient_evidence" or not exec_result.trace:
        return None

    trace_by_idx = {step["operation_index"]: step for step in exec_result.trace}

    # Walk the trace in execution order to find the root cause of U
    for step in exec_result.trace:
        idx = int(step["operation_index"])
        op = _norm(step.get("operation"))
        arg = str(step.get("argument") or "").strip()
        deps = list(step.get("dependencies") or [])
        oids = list(step.get("object_ids") or [])

        # 1. Missing object at select
        if op == "select" and not oids:
            label, _ = _split_explicit_id(arg)
            label = _norm(label)
            if label and label not in {"_", "scene"}:
                return EvidenceGap(
                    gap_type="missing_object",
                    operation_index=idx,
                    target_label=label,
                    prompt=(
                        f"Look carefully at the image. Is there a {label} clearly visible? "
                        "Answer ONLY 'yes' or 'no'."
                    ),
                )

        # 2. Missing attribute at filter / verify when upstream object exists
        if (op.startswith("filter ") or op.startswith("verify ")) and op != "verify rel":
            attr = op.split(" ", 1)[1].strip()
            upstream_oids = [
                oid for d in deps for oid in (trace_by_idx.get(d, {}).get("object_ids") or [])
            ]
            if upstream_oids and step.get("status") == "insufficient_evidence":
                obj = state.objects.get(upstream_oids[0])
                obj_name = obj.name if obj is not None else "object"
                raw_val = arg[4:-1].strip() if arg.startswith("not(") and arg.endswith(")") else arg
                return EvidenceGap(
                    gap_type="missing_attribute",
                    operation_index=idx,
                    target_label=obj_name,
                    attribute=attr,
                    expected_value=_norm(raw_val),
                    prompt=(
                        f"Look closely at the {obj_name} in the image. "
                        f"Is its {attr} {raw_val}? Answer ONLY 'yes' or 'no'."
                    ),
                )

        # 3. Missing attribute at query when upstream object exists
        if op == "query" and step.get("status") == "insufficient_evidence":
            upstream_oids = [
                oid for d in deps for oid in (trace_by_idx.get(d, {}).get("object_ids") or [])
            ]
            if upstream_oids and _norm(arg) != "name":
                obj = state.objects.get(upstream_oids[0])
                obj_name = obj.name if obj is not None else "object"
                attr = _norm(arg)
                return EvidenceGap(
                    gap_type="missing_query_attribute",
                    operation_index=idx,
                    target_label=obj_name,
                    attribute=attr,
                    prompt=(
                        f"Look closely at the {obj_name} in the image. "
                        f"What is the {attr} of the {obj_name}? Answer in 1-2 words only."
                    ),
                )

        # 4. Missing directed relation at relate / verify rel when anchor exists
        if op in {"relate", "verify rel"}:
            upstream_oids = [
                oid for d in deps for oid in (trace_by_idx.get(d, {}).get("object_ids") or [])
            ]
            if upstream_oids and (not oids or step.get("status") == "insufficient_evidence"):
                rel_arg, _ = _split_explicit_id(arg)
                parts = [p.strip() for p in rel_arg.split(",")]
                if len(parts) == 3 and parts[2] in {"s", "o"}:
                    tgt_label, rel_name, direction = _norm(parts[0]), _norm(parts[1]), parts[2]
                    anchor_obj = state.objects.get(upstream_oids[0])
                    anchor_name = anchor_obj.name if anchor_obj is not None else "object"
                    if tgt_label == "_":
                        q_str = (
                            f"Look closely at the {anchor_name} in the image. "
                            + (
                                f"What is {rel_name} the {anchor_name}?"
                                if direction == "s"
                                else f"What is the {anchor_name} {rel_name}?"
                            )
                            + " Answer in 1-2 words only."
                        )
                    else:
                        q_str = (
                            "Look closely at the image. "
                            + (
                                f"Is there a {tgt_label} {rel_name} the {anchor_name}?"
                                if direction == "s"
                                else f"Is the {anchor_name} {rel_name} a {tgt_label}?"
                            )
                            + " Answer ONLY 'yes' or 'no'."
                        )
                    return EvidenceGap(
                        gap_type="missing_relation",
                        operation_index=idx,
                        target_label=anchor_name,
                        relation=rel_name,
                        other_label=tgt_label,
                        direction=direction,
                        prompt=q_str,
                    )

    return None


def _clean_short_answer(raw: str) -> str:
    text = _norm(raw)
    text = re.sub(r"^(?:the|a|an)\s+", "", text)
    text = re.sub(r"[.!?,;]+$", "", text).strip()
    return text


def apply_verification_to_state(
    state: SemanticState,
    gap: EvidenceGap,
    raw_response: str,
) -> tuple[SemanticState, bool]:
    """Patch one verified micro-query answer into ``SemanticState``.

    Returns ``(updated_state, patched_flag)``.  Never invents unverified facts.
    """
    ans = _clean_short_answer(raw_response)
    if not ans:
        return state, False

    objs = dict(state.objects)

    if gap.gap_type == "missing_object":
        if ans.startswith("yes"):
            oid = f"verified:{gap.target_label}"
            if oid not in objs:
                objs[oid] = SemanticObject(
                    object_id=oid,
                    name=gap.target_label,
                    source_step_ids=("active_u_verify",),
                    field_paths=(f"/active_u/objects/{gap.target_label}",),
                )
            return SemanticState(
                objects=objs,
                width=state.width,
                height=state.height,
                closed_world=state.closed_world,
                source_kind=f"{state.source_kind}+active_u",
                source_sha256=state.source_sha256,
            ), True
        return state, False

    if gap.gap_type == "missing_attribute" and gap.attribute and gap.expected_value:
        matched_ids = [oid for oid, o in objs.items() if _norm(o.name) == _norm(gap.target_label)]
        if not matched_ids:
            return state, False
        if ans.startswith("yes") or ans.startswith("no"):
            val_to_add = gap.expected_value if ans.startswith("yes") else f"not_{gap.expected_value}"
            for oid in matched_ids:
                o = objs[oid]
                typed = dict(o.typed_attributes)
                existing_vals = set(typed.get(gap.attribute, ()))
                existing_vals.add(val_to_add)
                typed[gap.attribute] = tuple(sorted(existing_vals))
                attrs = tuple(sorted(set(o.attributes) | ({val_to_add} if ans.startswith("yes") else set())))
                objs[oid] = SemanticObject(
                    object_id=o.object_id,
                    name=o.name,
                    attributes=attrs,
                    typed_attributes=typed,
                    relations=o.relations,
                    bbox=o.bbox,
                    source_step_ids=o.source_step_ids + ("active_u_verify",),
                    field_paths=o.field_paths + (f"/active_u/attr/{gap.target_label}/{gap.attribute}",),
                )
            return SemanticState(
                objects=objs,
                width=state.width,
                height=state.height,
                closed_world=state.closed_world,
                source_kind=f"{state.source_kind}+active_u",
                source_sha256=state.source_sha256,
            ), True
        return state, False

    if gap.gap_type == "missing_query_attribute" and gap.attribute:
        matched_ids = [oid for oid, o in objs.items() if _norm(o.name) == _norm(gap.target_label)]
        if not matched_ids or len(ans.split()) > 3:
            return state, False
        for oid in matched_ids:
            o = objs[oid]
            typed = dict(o.typed_attributes)
            typed[gap.attribute] = tuple(sorted(set(typed.get(gap.attribute, ())) | {ans}))
            objs[oid] = SemanticObject(
                object_id=o.object_id,
                name=o.name,
                attributes=tuple(sorted(set(o.attributes) | {ans})),
                typed_attributes=typed,
                relations=o.relations,
                bbox=o.bbox,
                source_step_ids=o.source_step_ids + ("active_u_verify",),
                field_paths=o.field_paths + (f"/active_u/query/{gap.target_label}/{gap.attribute}",),
            )
        return SemanticState(
            objects=objs,
            width=state.width,
            height=state.height,
            closed_world=state.closed_world,
            source_kind=f"{state.source_kind}+active_u",
            source_sha256=state.source_sha256,
        ), True

    if gap.gap_type == "missing_relation" and gap.relation and gap.direction:
        anchor_ids = [oid for oid, o in objs.items() if _norm(o.name) == _norm(gap.target_label)]
        if not anchor_ids:
            return state, False
        anchor_id = anchor_ids[0]

        if gap.other_label == "_":
            if ans in {"none", "nothing", "no", "unknown"} or len(ans.split()) > 3:
                return state, False
            other_name = ans
        else:
            if not ans.startswith("yes"):
                return state, False
            other_name = gap.other_label or ""
            if not other_name:
                return state, False

        other_ids = [oid for oid, o in objs.items() if _norm(o.name) == _norm(other_name)]
        if other_ids:
            other_id = other_ids[0]
        else:
            other_id = f"verified:{other_name}"
            objs[other_id] = SemanticObject(
                object_id=other_id,
                name=other_name,
                source_step_ids=("active_u_verify",),
                field_paths=(f"/active_u/objects/{other_name}",),
            )

        src_id, dst_id = (other_id, anchor_id) if gap.direction == "s" else (anchor_id, other_id)
        src_obj = objs[src_id]
        new_rels = src_obj.relations + ({"name": gap.relation, "object": dst_id},)
        objs[src_id] = SemanticObject(
            object_id=src_obj.object_id,
            name=src_obj.name,
            attributes=src_obj.attributes,
            typed_attributes=src_obj.typed_attributes,
            relations=new_rels,
            bbox=src_obj.bbox,
            source_step_ids=src_obj.source_step_ids + ("active_u_verify",),
            field_paths=src_obj.field_paths + (f"/active_u/rel/{src_id}/{gap.relation}/{dst_id}",),
        )
        return SemanticState(
            objects=objs,
            width=state.width,
            height=state.height,
            closed_world=state.closed_world,
            source_kind=f"{state.source_kind}+active_u",
            source_sha256=state.source_sha256,
        ), True

    return state, False


def build_verification_gate_prompt(question: str, candidate_answer: str) -> str:
    """Build a 1-call cross-check prompt to gate noisy non-Oracle SGG answers."""
    return (
        f"Look closely at the image.\n"
        f"Question: {question}\n"
        f"Proposed answer: {candidate_answer}\n"
        "Is the proposed answer clearly supported by the image? Answer ONLY 'yes' or 'no'."
    )
