"""Tests for development-disjoint sampling and frozen GQA protocol enforcement."""

import importlib.util
import json
from pathlib import Path

import pytest

from florence_forge.evaluation import gqa_protocol


def _load_prepare_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "prepare_gqa_subset.py"
    spec = importlib.util.spec_from_file_location("prepare_gqa_subset", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _frozen_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(gqa_protocol, "CODE_FILES", ("code.py",))
    (tmp_path / "code.py").write_text("print('frozen')\n", encoding="utf-8")
    model = tmp_path / "models" / "paligemma-3b-mix-224"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}", encoding="utf-8")
    (model / "weights.safetensors").write_bytes(b"weights")
    development = tmp_path / "data" / "dev" / "subset_manifest.json"
    _write_json(development, {"question_ids": ["q1"]})
    protocol = gqa_protocol.create_protocol(
        tmp_path, [development], sample_count=2, selection_seed=7
    )
    protocol_path = tmp_path / "configs" / "holdout.json"
    _write_json(protocol_path, protocol)

    data_dir = tmp_path / protocol["data"]["directory"]
    questions = {"q2": {"imageId": "i2"}, "q3": {"imageId": "i3"}}
    questions_path = data_dir / "questions.json"
    _write_json(questions_path, questions)
    image_hashes = {}
    for image_id in ("i2", "i3"):
        image = data_dir / "images" / f"{image_id}.jpg"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(image_id.encode())
        image_hashes[image_id] = gqa_protocol.sha256_file(image)
    _write_json(
        data_dir / "subset_manifest.json",
        {
            "selection": {
                "seed": 7,
                "max_samples": 2,
                "excluded_question_ids": ["q1"],
                "excluded_question_ids_sha256": protocol["data"][
                    "excluded_question_ids_sha256"
                ],
            },
            "question_ids": ["q2", "q3"],
            "questions_sha256": gqa_protocol.sha256_file(questions_path),
            "image_ids": ["i2", "i3"],
            "images_sha256": image_hashes,
        },
    )
    return protocol_path


def test_sampling_excludes_development_ids_deterministically():
    module = _load_prepare_module()
    payload = {f"q{index}": {"value": index} for index in range(6)}

    first = module._select_questions(payload, 3, 11, {"q0", "q1"})
    second = module._select_questions(payload, 3, 11, {"q0", "q1"})

    assert first == second
    assert {"q0", "q1"}.isdisjoint(first)
    with pytest.raises(ValueError, match="after exclusions"):
        module._select_questions(payload, 5, 11, {"q0", "q1"})


def test_binding_and_validation_enforce_code_and_data_hashes(tmp_path, monkeypatch):
    protocol_path = _frozen_fixture(tmp_path, monkeypatch)

    observed = gqa_protocol.bind_protocol_data(protocol_path, tmp_path)
    validated = gqa_protocol.validate_protocol(protocol_path, tmp_path)

    assert observed["question_count"] == 2
    assert observed["image_count"] == 2
    assert validated["protocol"]["status"] == "frozen"
    with pytest.raises(ValueError, match="already bound"):
        gqa_protocol.bind_protocol_data(protocol_path, tmp_path)

    (tmp_path / "code.py").write_text("print('changed')\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Frozen code hash mismatch"):
        gqa_protocol.validate_protocol(protocol_path, tmp_path)


def test_validation_rejects_development_contamination(tmp_path, monkeypatch):
    protocol_path = _frozen_fixture(tmp_path, monkeypatch)
    gqa_protocol.bind_protocol_data(protocol_path, tmp_path)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    data_dir = tmp_path / protocol["data"]["directory"]
    questions_path = data_dir / "questions.json"
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    questions["q1"] = questions.pop("q2")
    _write_json(questions_path, questions)

    with pytest.raises(ValueError, match="manifest question IDs"):
        gqa_protocol.validate_protocol(protocol_path, tmp_path)
