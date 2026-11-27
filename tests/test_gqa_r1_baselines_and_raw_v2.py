"""Tests for VisProg/ViperGPT program baselines and raw_evidence_v2 extractor."""

from __future__ import annotations

import pytest

from florence_forge.evaluation.gqa.program_baselines import (
    _validate_viper_ast,
    run_vipergpt_style,
    run_visprog_style,
)
from florence_forge.evaluation.gqa.raw_evidence_v2 import build_raw_faithful_observation_v2
from florence_forge.evaluation.gqa.semantic_state import (
    SemanticObject,
    SemanticState,
    execute_semantic_program,
    state_from_raw_observation,
)


def _demo_state() -> SemanticState:
    return SemanticState(
        objects={
            "1": SemanticObject(
                object_id="1",
                name="man",
                attributes=("standing",),
                relations=({"name": "wearing", "object": "2"},),
                bbox=(10, 10, 30, 80),
            ),
            "2": SemanticObject(
                object_id="2",
                name="coat",
                attributes=("blue",),
                bbox=(15, 20, 20, 40),
            ),
        },
        width=100.0,
        height=100.0,
        closed_world=False,
    )


def test_visprog_and_vipergpt_match_on_positive_relate_query():
    state = _demo_state()
    prog = [
        {"operation": "select", "dependencies": [], "argument": "man"},
        {"operation": "relate", "dependencies": [0], "argument": "_,wearing,o"},
        {"operation": "query", "dependencies": [1], "argument": "name"},
    ]
    r1 = execute_semantic_program(state, prog)
    vp = run_visprog_style(state, prog)
    vg = run_vipergpt_style(state, prog)
    assert r1.status == "executed" and r1.answer == "coat"
    assert vp.status == "executed" and vp.answer == "coat"
    assert vg.status == "executed" and vg.answer == "coat"
    assert "execute_command" in (vg.generated_code or "")


def test_open_world_abstains_while_visprog_and_vipergpt_fabricate_no():
    state = _demo_state()
    prog = [
        {"operation": "select", "dependencies": [], "argument": "truck"},
        {"operation": "exist", "dependencies": [0], "argument": "?"},
    ]
    r1 = execute_semantic_program(state, prog)
    vp = run_visprog_style(state, prog)
    vg = run_vipergpt_style(state, prog)
    # R1 explicitly abstains on missing evidence
    assert r1.status == "insufficient_evidence" and r1.answer is None
    # Classic two-valued VisProg / ViperGPT fabricate "no"
    assert vp.status == "executed" and vp.answer == "no"
    assert vg.status == "executed" and vg.answer == "no"


def test_viper_ast_sandbox_rejects_imports_and_dunders():
    with pytest.raises(ValueError, match="Disallowed AST"):
        _validate_viper_ast("import os\ndef execute_command(p): return os.getcwd()")
    with pytest.raises(ValueError, match="Private attribute"):
        _validate_viper_ast("def execute_command(p): return p.__class__")


def test_raw_evidence_v2_extracts_multitype_attrs_relations_and_det_boxes():
    prediction = {
        "question_id": "q100",
        "image_id": "img100",
        "mode": "fixed_pipeline",
        "result": {
            "steps": [
                {
                    "task_name": "OD",
                    "attempts": 1,
                    "raw_output": "<loc0100><loc0200><loc0300><loc0500> bike",
                },
                {
                    "task_name": "CAPTION",
                    "attempts": 1,
                    "raw_output": "A tall man is wearing a blue coat and sitting on a wooden bench.",
                },
            ]
        },
    }
    question = {
        "semantic": [
            {"operation": "select", "dependencies": [], "argument": "man (1)"},
            {"operation": "relate", "dependencies": [0], "argument": "_,wearing,o (2)"},
            {"operation": "query", "dependencies": [1], "argument": "name"},
        ]
    }
    obs = build_raw_faithful_observation_v2(prediction, question)
    assert obs["schema_version"] == 2
    rel_fields = [f for f in obs["fields"] if "/relations/" in f["field_path"]]
    attr_fields = [f for f in obs["fields"] if "/attributes/" in f["field_path"]]
    assert any(
        f["value"]["source"] == "man"
        and f["value"]["relation"] == "wearing"
        and f["value"]["target"] == "coat"
        for f in rel_fields
    )
    assert any(f["value"]["attribute"] == "material" and f["value"]["value"] == "wooden" for f in attr_fields)
    assert any(f["value"]["attribute"] == "color" and f["value"]["value"] == "blue" for f in attr_fields)

    state = state_from_raw_observation(obs)
    assert "raw:bike" in state.objects
    assert state.objects["raw:bike"].bbox is not None
    # Execute relate + query over raw_v2 state!
    res = execute_semantic_program(state, [
        {"operation": "select", "dependencies": [], "argument": "man"},
        {"operation": "relate", "dependencies": [0], "argument": "_,wearing,o"},
        {"operation": "query", "dependencies": [1], "argument": "name"},
    ])
    assert res.status == "executed"
    assert res.answer == "coat"
