"""Offline tests for GQA question metadata and difficulty handling."""

import json

import pytest

from florence_forge.evaluation.gqa_dataset import (
    infer_gqa_difficulty,
    load_gqa_examples,
    normalize_gqa_answer,
    summarize_gqa_difficulty,
)


def test_load_official_mapping_aliases_and_difficulty(tmp_path):
    source = tmp_path / "questions.json"
    source.write_text(
        json.dumps(
            {
                "q1": {
                    "imageId": "img1",
                    "question": "What is red?",
                    "fullAnswer": "The apple",
                    "operations": [{"name": "select"}],
                },
                "q2": {
                    "image_id": "img2.jpg",
                    "question": "Where is it?",
                    "answer": "left",
                    "semantic": [{"operation": "select"}, {"operation": "relate"}],
                },
                "q3": {
                    "imageId": "img3",
                    "question": "How many?",
                    "answer": "2",
                    "program": "select; filter; count",
                },
                "q4": {"imageId": "img4", "question": "Why?", "answer": "unknown"},
            }
        ),
        encoding="utf-8",
    )

    examples = load_gqa_examples(source, image_root=tmp_path / "images")

    assert [item.question_id for item in examples] == ["q1", "q2", "q3", "q4"]
    assert examples[0].answer == "The apple"
    assert examples[0].image_path == (tmp_path / "images" / "img1.jpg").resolve()
    assert examples[1].image_path.name == "img2.jpg"
    assert [item.structured_steps for item in examples] == [1, 2, 3, None]
    assert [item.difficulty for item in examples] == ["1", "2", "3+", "unknown"]
    assert summarize_gqa_difficulty(examples) == {"1": 1, "2": 1, "3+": 1, "unknown": 1}
    assert examples[2].raw_metadata["program"] == "select; filter; count"


def test_load_json_list_and_jsonl(tmp_path):
    records = [
        {"id": "a", "image": "a", "question": "A?", "answer": "yes"},
        {
            "question_id": "b",
            "image_id": "b",
            "question": "B?",
            "full_answer": "no",
            "operations": [{}, {}],
        },
    ]
    json_path = tmp_path / "list.json"
    json_path.write_text(json.dumps(records), encoding="utf-8")
    jsonl_path = tmp_path / "questions.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(row) for row in records), encoding="utf-8")

    from_json = load_gqa_examples(json_path, image_root=tmp_path)
    from_jsonl = load_gqa_examples(jsonl_path, image_root=tmp_path)

    assert [item.to_dict() for item in from_json] == [item.to_dict() for item in from_jsonl]
    assert [item.question_id for item in from_jsonl] == ["a", "b"]


def test_sampling_is_deterministic_and_local(tmp_path):
    records = {
        f"q{index}": {
            "imageId": f"img{index}",
            "question": "Question?",
            "answer": "answer",
        }
        for index in range(6)
    }
    source = tmp_path / "questions.json"
    source.write_text(json.dumps(records), encoding="utf-8")

    first = load_gqa_examples(source, image_root=tmp_path, max_samples=3, seed=17)
    second = load_gqa_examples(source, image_root=tmp_path, max_samples=3, seed=17)
    different = load_gqa_examples(source, image_root=tmp_path, max_samples=3, seed=18)

    assert [item.question_id for item in first] == [item.question_id for item in second]
    assert [item.question_id for item in first] != [item.question_id for item in different]
    assert len(first) == 3


def test_answer_normalization_is_conservative():
    assert normalize_gqa_answer("  The RED, dog! ") == "red dog"
    assert normalize_gqa_answer("two") != normalize_gqa_answer("2")
    assert normalize_gqa_answer(None) == ""
    assert infer_gqa_difficulty(0) == "unknown"
    assert infer_gqa_difficulty(4) == "3+"


def test_relative_image_requires_explicit_root(tmp_path):
    source = tmp_path / "questions.json"
    source.write_text(
        json.dumps([{"id": "q", "image": "img", "question": "Q?", "answer": "a"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="image_root"):
        load_gqa_examples(source)


def test_invalid_jsonl_reports_line(tmp_path):
    source = tmp_path / "questions.jsonl"
    source.write_text("{}\nnot-json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_gqa_examples(source, image_root=tmp_path)


def test_official_short_answer_is_preferred_for_exact_match(tmp_path):
    source = tmp_path / "questions.json"
    source.write_text(
        json.dumps(
            [{
                "id": "q",
                "imageId": "img",
                "question": "What color?",
                "answer": "red",
                "fullAnswer": "The dog is red.",
            }]
        ),
        encoding="utf-8",
    )
    example = load_gqa_examples(source, image_root=tmp_path)[0]
    assert example.answer == "red"
    assert example.raw_metadata["fullAnswer"] == "The dog is red."
