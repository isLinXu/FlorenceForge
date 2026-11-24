"""Tests for the answer-only E7 prompt and surface-format constraints."""

import pytest

from florence_forge.evaluation.agentic_gqa_benchmark import default_gqa_vqa_predict
from florence_forge.evaluation.gqa_answer_interface import (
    build_gqa_answer_prompt,
    infer_gqa_answer_spec,
    validate_gqa_answer_format,
)


def test_current_prompt_is_byte_compatible():
    prompt, spec = build_gqa_answer_prompt("What is this?", "a train", answer_interface="current")
    assert prompt == (
        "Answer with one short phrase, not a sentence or explanation.\n"
        "Question: What is this?\nVisual observations:\na train\nAnswer:"
    )
    assert spec.kind == "open"
    assert build_gqa_answer_prompt("What is this?", None)[0] == "What is this?"


@pytest.mark.parametrize("structural", ["verify", "logical", "compare"])
def test_binary_structural_types_require_yes_or_no(structural):
    metadata = {
        "types": {"structural": structural},
        "answer": "not-an-allowed-output",
        "fullAnswer": "must not leak",
    }
    prompt, spec = build_gqa_answer_prompt(
        "Do you see a truck or train?", "a train", answer_interface="question_type", question_metadata=metadata
    )
    assert spec.kind == "binary"
    assert "yes or no" in prompt
    assert "not-an-allowed-output" not in prompt
    assert "must not leak" not in prompt
    assert validate_gqa_answer_format("Yes.", spec)
    assert not validate_gqa_answer_format("a train", spec)


def test_choice_options_come_only_from_declared_semantic_program():
    metadata = {
        "types": {"structural": "choose"},
        "semantic": [{"operation": "choose hposition", "argument": "left|right"}],
        "answer": "gold-must-not-leak",
    }
    prompt, spec = build_gqa_answer_prompt(
        "Which side?", None, answer_interface="question_type", question_metadata=metadata
    )
    assert spec.allowed_answers == ("left", "right")
    assert "left | right" in prompt
    assert "gold-must-not-leak" not in prompt
    assert validate_gqa_answer_format("left", spec)
    assert not validate_gqa_answer_format("yes", spec)


def test_open_format_is_short_nonempty_and_not_state_token():
    spec = infer_gqa_answer_spec("What is on the table?", {"types": {"structural": "query"}})
    assert spec.kind == "open"
    assert validate_gqa_answer_format("game controller", spec)
    assert not validate_gqa_answer_format("", spec)
    assert not validate_gqa_answer_format("via", spec)
    assert not validate_gqa_answer_format("one two three four five", spec)


def test_choose_without_distinct_declared_options_fails_explicitly():
    with pytest.raises(ValueError, match="distinct declared choices"):
        infer_gqa_answer_spec("Left or right?", {"types": {"structural": "choose"}})
    with pytest.raises(ValueError, match="distinct declared choices"):
        infer_gqa_answer_spec(
            "Left or right?",
            {"types": {"structural": "choose"}, "semantic": [{"operation": "choose", "argument": "left|left"}]},
        )


def test_unknown_interface_fails_before_backend_call():
    with pytest.raises(ValueError, match="Unknown GQA answer interface"):
        build_gqa_answer_prompt("Question?", None, answer_interface="unknown")


def test_default_predictor_uses_answer_interface_without_changing_output_text():
    class Backend:
        def predict_task(self, **kwargs):
            self.prompt = kwargs["text_input"]
            return "yes"

    backend = Backend()
    result = default_gqa_vqa_predict(
        backend,
        "image",
        "Is the cabin standing?",
        "a cabin",
        answer_interface="question_type",
        question_metadata={"types": {"structural": "verify"}, "answer": "no"},
    )
    assert result == "yes"
    assert backend.prompt.startswith("Answer with exactly one allowed answer: yes or no.")
    assert "Visual observations:\na cabin" in backend.prompt
