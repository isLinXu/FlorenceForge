"""Contract checks for GroundingPI's image-bearing chat prompts."""

from types import SimpleNamespace

import torch

from florence_forge.core.backends import GroundingPIBackend, VLMBackendRegistry


def test_groundingpi_encode_adds_chat_image_and_keeps_grid():
    class Processor:
        image_token = "<|image_pad|>"

        def apply_chat_template(self, messages, **kwargs):
            assert messages[0]["content"][0] == {"type": "image"}
            return self.image_token + messages[0]["content"][1]["text"]

        def __call__(self, text, images, **kwargs):
            assert text == ["<|image_pad|>find cup"]
            return {"input_ids": torch.tensor([[1]]), "pixel_values": torch.ones(1),
                    "image_grid_thw": torch.tensor([[1, 2, 2]])}

    backend = GroundingPIBackend(SimpleNamespace(device="cpu"))
    backend._processor = Processor()
    backend._model = torch.nn.Linear(1, 1)
    result = backend.encode([object()], "find cup")
    assert result["image_grid_thw"].tolist() == [[1, 2, 2]]
    assert VLMBackendRegistry.get_backend_class("groundingpi") is GroundingPIBackend


def test_adapter_export_includes_image_preprocessor(tmp_path):
    class Processor:
        def save_pretrained(self, path):
            (path / "processor_config.json").write_text("{}")

    class Model(torch.nn.Module):
        def save_pretrained(self, path):
            pass

    base = tmp_path / "base"
    base.mkdir()
    (base / "preprocessor_config.json").write_text('{"test": true}')
    backend = GroundingPIBackend(SimpleNamespace(model_name=str(base), device="cpu"))
    backend._processor = Processor()
    backend._model = Model()
    export = tmp_path / "adapter"
    backend.save_pretrained(export)
    assert (export / "preprocessor_config.json").read_text() == '{"test": true}'


def test_groundingpi_scoring_rejects_incomplete_or_mixed_none():
    import pytest
    from docs.cases.groundingpi.evaluate import parse

    prefix = "<|object_ref_start|>cup<|object_ref_end|><|box_start|>"
    assert parse(prefix + "None<|box_end|><|im_end|>") == "[]"
    with pytest.raises(ValueError):
        parse(prefix + "None,<1><2><3><4><|box_end|><|im_end|>")
    with pytest.raises(ValueError):
        parse(prefix + "<1><2><3><4><|box_end|>")


def test_locateanything_parses_multiple_box_tags():
    import json
    from docs.cases.locateanything.evaluate import parse

    output = "<ref>cup</ref><box><100><200><300><400></box><box><500><600><700><800></box><|im_end|>"
    boxes = json.loads(parse(output))
    assert [box["bbox"] for box in boxes] == [[100, 200, 300, 400], [500, 599, 699, 799]]


def test_groundanything_client_preserves_invalid_result(monkeypatch):
    import sys
    from types import ModuleType
    from florence_forge.deployment.groundanything import GroundAnythingClient

    result = SimpleNamespace(valid=False, raw_output="incomplete")

    class Client:
        def __init__(self, **kwargs):
            pass

        def predict(self, image, phrase, *, task, max_tokens):
            assert task == "bbox" and max_tokens == 24
            return result

    module = ModuleType("grounding_anything")
    module.GroundingAnything = Client
    monkeypatch.setitem(sys.modules, "grounding_anything", module)
    assert GroundAnythingClient().predict("image.jpg", "cup", max_tokens=24) is result
