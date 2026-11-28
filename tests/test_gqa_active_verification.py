"""Unit tests for Active U-Guided Verification (gap extraction, state patching, re-execution)."""

from __future__ import annotations

from florence_forge.evaluation.gqa.active_verification import (
    apply_verification_to_state,
    build_verification_gate_prompt,
    extract_evidence_gap,
)
from florence_forge.evaluation.gqa.semantic_state import (
    SemanticObject,
    SemanticState,
    execute_semantic_program,
)


def test_active_u_detects_missing_attribute_and_resolves_after_patching():
    # Object exists ("table") but lacks material attribute -> U
    state = SemanticState(
        objects={
            "1": SemanticObject(object_id="1", name="table", attributes=()),
        },
        closed_world=False,
        source_kind="real_vlm_sgg",
    )
    prog = [
        {"operation": "select", "dependencies": [], "argument": "table"},
        {"operation": "verify material", "dependencies": [0], "argument": "wooden"},
    ]
    res1 = execute_semantic_program(state, prog)
    assert res1.status == "insufficient_evidence"

    gap = extract_evidence_gap(res1, prog, state)
    assert gap is not None
    assert gap.gap_type == "missing_attribute"
    assert gap.target_label == "table"
    assert gap.attribute == "material"
    assert gap.expected_value == "wooden"

    patched_state, changed = apply_verification_to_state(state, gap, "yes")
    assert changed is True
    res2 = execute_semantic_program(patched_state, prog)
    assert res2.status == "executed"
    assert res2.answer == "yes"

    # Explicit negative verification ("no") yields deterministic "no" via explicit_negation!
    neg_state, changed_neg = apply_verification_to_state(state, gap, "no")
    assert changed_neg is True
    res_neg = execute_semantic_program(neg_state, prog)
    assert res_neg.status == "executed"
    assert res_neg.answer == "no"


def test_active_u_detects_missing_relation_and_resolves_query():
    state = SemanticState(
        objects={
            "1": SemanticObject(object_id="1", name="man", attributes=("standing",)),
        },
        closed_world=False,
        source_kind="real_vlm_sgg",
    )
    prog = [
        {"operation": "select", "dependencies": [], "argument": "man"},
        {"operation": "relate", "dependencies": [0], "argument": "_,wearing,o"},
        {"operation": "query", "dependencies": [1], "argument": "name"},
    ]
    res1 = execute_semantic_program(state, prog)
    assert res1.status == "insufficient_evidence"

    gap = extract_evidence_gap(res1, prog, state)
    assert gap is not None
    assert gap.gap_type == "missing_relation"
    assert gap.relation == "wearing"
    assert gap.direction == "o"

    patched, changed = apply_verification_to_state(state, gap, "a blue jacket")
    assert changed is True
    res2 = execute_semantic_program(patched, prog)
    assert res2.status == "executed"
    assert res2.answer == "blue jacket"


def test_verification_gate_prompt_contains_candidate():
    p = build_verification_gate_prompt("What color is the car?", "red")
    assert "What color is the car?" in p and "red" in p
