"""Unit and integration tests for R1 Executable Semantic State and E9 6-arm matrix."""

from __future__ import annotations

import pytest

from florence_forge.evaluation.gqa.e9_matrix import evaluate_e9_matrix, render_e9_markdown
from florence_forge.evaluation.gqa.program_parser import compare_programs, parse_gqa_question
from florence_forge.evaluation.gqa.semantic_state import (
    SemanticObject,
    SemanticState,
    execute_semantic_program,
    state_from_oracle_evidence,
    state_from_raw_observation,
)


def _sample_state(*, closed_world: bool = False) -> SemanticState:
    return SemanticState(
        objects={
            "1": SemanticObject(
                object_id="1",
                name="man",
                attributes=("standing", "tall"),
                relations=({"name": "wearing", "object": "2"},),
                bbox=(10, 10, 40, 80),
                field_paths=("/nodes/1",),
            ),
            "2": SemanticObject(
                object_id="2",
                name="coat",
                attributes=("blue", "leather"),
                bbox=(15, 20, 30, 40),
                field_paths=("/nodes/2",),
            ),
            "3": SemanticObject(
                object_id="3",
                name="bread",
                attributes=("square", "brown"),
                bbox=(70, 20, 20, 20),
                field_paths=("/nodes/3",),
            ),
        },
        width=100.0,
        height=100.0,
        closed_world=closed_world,
        source_kind="oracle_evidence",
    )


def test_relate_and_query_name_selects_terminal_object():
    state = _sample_state()
    program = [
        {"operation": "select", "dependencies": [], "argument": "man"},
        {"operation": "relate", "dependencies": [0], "argument": "_,wearing,o"},
        {"operation": "query", "dependencies": [1], "argument": "name"},
    ]
    res = execute_semantic_program(state, program)
    assert res.status == "executed"
    assert res.answer == "coat"
    assert "2" in res.evidence_refs
    assert res.terminal_object_ids == ["2"]


def test_open_world_missing_object_does_not_fabricate_no():
    open_state = _sample_state(closed_world=False)
    closed_state = _sample_state(closed_world=True)
    program = [
        {"operation": "select", "dependencies": [], "argument": "truck"},
        {"operation": "exist", "dependencies": [0], "argument": "?"},
    ]
    res_open = execute_semantic_program(open_state, program)
    assert res_open.status == "insufficient_evidence"
    assert res_open.answer is None
    assert res_open.negation_basis == "missing_evidence"

    res_closed = execute_semantic_program(closed_state, program)
    assert res_closed.status == "executed"
    assert res_closed.answer == "no"
    assert res_closed.negation_basis == "closed_world"


def test_kleene_three_valued_or_handles_unresolved_branch():
    state = _sample_state(closed_world=False)
    # Branch 1 (coat) exists -> True; Branch 2 (truck) missing -> Unknown; True OR Unknown -> True
    program = [
        {"operation": "select", "dependencies": [], "argument": "coat"},
        {"operation": "exist", "dependencies": [0], "argument": "?"},
        {"operation": "select", "dependencies": [], "argument": "truck"},
        {"operation": "exist", "dependencies": [2], "argument": "?"},
        {"operation": "or", "dependencies": [1, 3], "argument": ""},
    ]
    res = execute_semantic_program(state, program)
    assert res.status == "executed"
    assert res.answer == "yes"


def test_choose_hposition_and_verify_shape():
    state = _sample_state()
    pos_prog = [
        {"operation": "select", "dependencies": [], "argument": "bread"},
        {"operation": "choose hposition", "dependencies": [0], "argument": "left|right"},
    ]
    pos_res = execute_semantic_program(state, pos_prog)
    assert pos_res.status == "executed"
    assert pos_res.answer == "right"

    shape_prog = [
        {"operation": "select", "dependencies": [], "argument": "bread"},
        {"operation": "verify shape", "dependencies": [0], "argument": "square"},
    ]
    shape_res = execute_semantic_program(state, shape_prog)
    assert shape_res.status == "executed"
    assert shape_res.answer == "yes"


def test_scene_level_select_is_explicitly_unexecutable():
    state = _sample_state()
    program = [
        {"operation": "select", "dependencies": [], "argument": "scene"},
        {"operation": "query", "dependencies": [0], "argument": "place"},
    ]
    res = execute_semantic_program(state, program)
    assert res.status == "unexecutable"
    assert res.answer is None
    assert "scene" in (res.fallback_reason or "")


def test_state_from_raw_observation_builds_typed_attributes_with_provenance():
    obs = {
        "source_trajectory_sha256": "abc123",
        "fields": [
            {
                "field_path": "/steps/1/mentions/sky/0",
                "value": "sky",
                "source_step_id": "1",
            },
            {
                "field_path": "/steps/1/attributes/sky/color/0",
                "value": {"object": "sky", "attribute": "color", "value": "gray"},
                "source_step_id": "1",
            },
        ],
    }
    state = state_from_raw_observation(obs)
    assert state.closed_world is False
    assert "raw:sky" in state.objects
    prog = [
        {"operation": "select", "dependencies": [], "argument": "sky"},
        {"operation": "query", "dependencies": [0], "argument": "color"},
    ]
    res = execute_semantic_program(state, prog)
    assert res.status == "executed"
    assert res.answer == "gray"
    assert "/steps/1/attributes/sky/color/0" in res.evidence_refs


@pytest.mark.parametrize(
    "question,expected_template",
    [
        ("What color is the sky?", "query_attr"),
        ("What is the man wearing?", "relate_query_obj"),
        ("Who is riding the motorcycle?", "relate_query_subj"),
        ("Are there both fruit and a bag?", "exist_and"),
        ("Is the bread on the left or on the right?", "choose_hposition"),
        ("Is the blue bike on the right side or on the left?", "choose_hposition"),
        ("Is the bread square?", "verify_attr"),
        ("Does the necktie appear to be gray?", "verify_look_attr"),
        ("Does the striped shirt have pink color?", "verify_have_attr"),
        ("Does the bread to the right of the other bread look square?", "verify_look_attr"),
        ("What animal is in the car?", "typed_relate_query_subj"),
        ("Which kind of vehicle is to the right of the bag?", "typed_relate_query_subj"),
        ("What is the piece of furniture that is to the left of the coffee table?", "generic_relate_query_subj"),
        ("What kind of clothing isn't white?", "query_negated_attr"),
        ("Who in the image is sitting?", "query_by_attr"),
        ("Is the building behind an airplane?", "verify_rel"),
        ("Are there any cats on the rug that looks black and red?", "exist_compositional"),
        ("Do the shirt and the coat have the same color?", "same_attr"),
    ],
)
def test_program_parser_templates(question: str, expected_template: str):
    parsed = parse_gqa_question(question)
    assert parsed.status == "parsed"
    assert parsed.template == expected_template
    assert len(parsed.program) >= 2


def test_program_parser_abstains_on_unsupported_question():
    parsed = parse_gqa_question("Why did the pedestrian cross the intersection?")
    assert parsed.status == "unparseable"
    assert parsed.program == []


def test_e9_matrix_end_to_end_and_markdown_rendering():
    questions = {
        "q1": {
            "question": "What is the man wearing?",
            "answer": "coat",
            "semantic": [
                {"operation": "select", "dependencies": [], "argument": "man (1)"},
                {"operation": "relate", "dependencies": [0], "argument": "_,wearing,o (2)"},
                {"operation": "query", "dependencies": [1], "argument": "name"},
            ],
        },
        "q2": {
            "question": "Why is the sky cloudy today?",
            "answer": "weather",
            "semantic": [],
        },
    }
    oracle_ev = [
        {
            "question_id": "q1",
            "nodes": [
                {"object_id": "1", "name": "man", "attributes": []},
                {"object_id": "2", "name": "coat", "attributes": ["blue"]},
            ],
            "edges": [{"source": "1", "relation": "wearing", "target": "2"}],
        },
        {"question_id": "q2", "nodes": [], "edges": []},
    ]
    raw_obs = [
        {"question_id": "q1", "fields": []},
        {"question_id": "q2", "fields": []},
    ]
    # E9-B (prompted VQA) got q1 wrong ("man") and q2 right ("weather")
    e9b = [
        {"question_id": "q1", "question": questions["q1"]["question"], "gold": "coat", "prediction": "man", "correct": False},
        {"question_id": "q2", "question": questions["q2"]["question"], "gold": "weather", "prediction": "weather", "correct": True},
    ]
    e9a = [
        {"question_id": "q1", "question": questions["q1"]["question"], "gold": "coat", "prediction": "shirt", "correct": False},
        {"question_id": "q2", "question": questions["q2"]["question"], "gold": "weather", "prediction": "weather", "correct": True},
    ]

    report = evaluate_e9_matrix(
        questions=questions,
        e9a_predictions=e9a,
        e9b_predictions=e9b,
        oracle_evidences=oracle_ev,
        raw_observations=raw_obs,
        unconsumed_audit_ids=["q1"],
        bootstrap_samples=200,
    )
    assert report["new_visual_calls"] == 0
    # E9-D repairs q1 via deterministic executor and keeps q2 via controlled VLM fallback -> 2/2
    assert report["arm_summaries"]["E9-B"]["correct"] == 1
    assert report["arm_summaries"]["E9-D"]["correct"] == 2
    assert report["arm_summaries"]["E9-E"]["correct"] == 1
    assert report["unconsumed_failure_repairs"]["E9-D"]["repaired_count"] == 1

    md = render_e9_markdown(report)
    assert "E9-D" in md and "E9-F" in md

    # Verify oracle evidence adapter & program comparison helpers
    st = state_from_oracle_evidence(oracle_ev[0])
    assert "1" in st.objects and "2" in st.objects
    cmp_p = compare_programs(parse_gqa_question(questions["q1"]["question"]).program, questions["q1"]["semantic"])
    assert cmp_p["exact_match"] is True
