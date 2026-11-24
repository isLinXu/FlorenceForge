from florence_forge.agentic import AdaptiveFlorenceAgent


class Backend:
    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []

    def predict_task(self, images, task_name, text_input=None, **kwargs):
        self.calls.append((task_name, text_input))
        output = self.outputs.get(task_name, "")
        if isinstance(output, Exception):
            raise output
        return output


def test_target_count_uses_grounding_and_reports_evidence():
    model = Backend({"CAPTION_TO_PHRASE_GROUNDING":
                     "cars<loc_10><loc_20><loc_40><loc_50><loc_100><loc_120><loc_200><loc_220>"})
    result = AdaptiveFlorenceAgent(model).run(None, "how many cars in the image?")
    assert model.calls == [("CAPTION_TO_PHRASE_GROUNDING", "cars")]
    assert result.status == "complete"
    assert result.observations["grounding"]["count"] == 2
    assert "not a verified" in result.observations["grounding"]["count_note"]


def test_zero_detections_does_not_claim_zero_objects():
    model = Backend({})
    result = AdaptiveFlorenceAgent(model).run(None, "locate the traffic light")
    assert result.status == "incomplete"
    assert result.observations["grounding"]["count"] is None


def test_ocr_falls_back_to_plain_text_when_region_call_fails():
    model = Backend({"OCR_WITH_REGION": RuntimeError("bad"), "OCR": "hello"})
    result = AdaptiveFlorenceAgent(model).run(None, "read the text")
    assert [x[0] for x in model.calls] == ["OCR_WITH_REGION", "OCR"]
    assert result.status == "complete"
    assert result.calls[0]["error"] and result.observations["ocr"] == "hello"


def test_call_budget_stops_fallback_and_other_operations():
    model = Backend({"OCR_WITH_REGION": "", "OCR": "hello", "DETAILED_CAPTION": "scene"})
    result = AdaptiveFlorenceAgent(model, max_calls=1).run(None, "read the text and describe")
    assert len(model.calls) == 1
    assert result.status == "incomplete"
    assert any("budget" in issue for issue in result.issues)


def test_recovery_reserves_budget_for_other_requested_tasks():
    model = Backend({"OCR_WITH_REGION": RuntimeError("bad"), "OCR": "hello",
                     "DETAILED_CAPTION": "street"})
    result = AdaptiveFlorenceAgent(model, max_calls=2).run(None, "read the text and describe")
    assert model.calls == [("OCR_WITH_REGION", None), ("DETAILED_CAPTION", None)]
    assert result.observations["description"] == "street"
    assert result.status == "incomplete"
    assert any("fallback skipped" in issue for issue in result.issues)


def test_missing_target_does_not_prevent_independent_description():
    model = Backend({"DETAILED_CAPTION": "street"})
    result = AdaptiveFlorenceAgent(model).run(None, "how many? describe the image")
    assert model.calls == [("DETAILED_CAPTION", None)]
    assert result.observations["description"] == "street"
    assert result.status == "incomplete"
    assert any("target phrase" in issue for issue in result.issues)


def test_malformed_grounding_is_not_counted():
    model = Backend({"CAPTION_TO_PHRASE_GROUNDING":
                     "car<loc_10><loc_20><loc_40><loc_50><loc_1>"})
    result = AdaptiveFlorenceAgent(model).run(None, "count the cars")
    assert result.status == "incomplete"
    assert "grounding" not in result.observations


def test_unsupported_or_missing_target_never_calls_model():
    model = Backend({})
    agent = AdaptiveFlorenceAgent(model)
    assert agent.run(None, "what color is it?").status == "incomplete"
    assert agent.run(None, "how many?").status == "incomplete"
    assert model.calls == []


def test_chinese_target_and_multiple_tasks():
    model = Backend({"CAPTION_TO_PHRASE_GROUNDING": "车<loc_10><loc_20><loc_40><loc_50>",
                     "DETAILED_CAPTION": "street"})
    result = AdaptiveFlorenceAgent(model).run(None, "定位车，并描述画面")
    assert model.calls == [("CAPTION_TO_PHRASE_GROUNDING", "车"), ("DETAILED_CAPTION", None)]
    assert result.status == "complete"


def test_general_detection_uses_native_od():
    model = Backend({"OD": "car<loc_10><loc_20><loc_40><loc_50>"})
    result = AdaptiveFlorenceAgent(model).run(None, "detect objects")
    assert model.calls == [("OD", None)]
    assert result.observations["detection"]["count"] == 1


def test_inspect_target_chains_grounding_to_native_region_description():
    model = Backend({"CAPTION_TO_PHRASE_GROUNDING": "car<loc_10><loc_20><loc_40><loc_50>",
                     "REGION_TO_DESCRIPTION": "a parked car"})
    result = AdaptiveFlorenceAgent(model, max_calls=2).inspect_target(None, "car")
    assert model.calls == [("CAPTION_TO_PHRASE_GROUNDING", "car"),
                           ("REGION_TO_DESCRIPTION", "<loc_10><loc_20><loc_40><loc_50>")]
    assert result.status == "complete"
    assert result.observations["region_description"]["box"] == [10, 20, 40, 50]
    assert result.observations["region_description"]["text"] == "a parked car"


def test_inspect_target_refuses_ambiguous_empty_invalid_or_insufficient_budget():
    for raw in ("", "car<loc_1><loc_2><loc_3><loc_4><loc_5><loc_6><loc_7><loc_8>",
                "car<loc_1><loc_2><loc_1><loc_4>"):
        model = Backend({"CAPTION_TO_PHRASE_GROUNDING": raw})
        result = AdaptiveFlorenceAgent(model).inspect_target(None, "car")
        assert result.status == "incomplete"
        assert len(model.calls) == 1
        assert "region_description" not in result.observations
    model = Backend({})
    assert AdaptiveFlorenceAgent(model, max_calls=1).inspect_target(None, "car").status == "incomplete"
    assert model.calls == []


def test_inspect_target_retains_grounding_when_region_call_fails():
    model = Backend({"CAPTION_TO_PHRASE_GROUNDING": "car<loc_10><loc_20><loc_40><loc_50>",
                     "REGION_TO_DESCRIPTION": RuntimeError("offline")})
    result = AdaptiveFlorenceAgent(model).inspect_target(None, "car")
    assert result.status == "incomplete"
    assert result.observations["grounding"]["boxes"] == [[10, 20, 40, 50]]
    assert result.calls[-1]["error"].startswith("RuntimeError")


def test_inspect_target_accepts_matching_structured_region_label():
    raw = "car<loc_10><loc_20><loc_40><loc_50>"
    result = AdaptiveFlorenceAgent(Backend({"CAPTION_TO_PHRASE_GROUNDING": raw,
                                            "REGION_TO_DESCRIPTION": raw})).inspect_target(None, "car")
    assert result.status == "complete"
    assert result.observations["region_description"]["source"] == "native_structured_region"
    assert result.observations["region_description"]["text"] == "car"
    assert result.calls[-1]["raw_output"] == raw


def test_inspect_target_rejects_mismatched_structured_location_output():
    raw = "car<loc_10><loc_20><loc_40><loc_50>"
    wrong = "car<loc_11><loc_20><loc_40><loc_50>"
    result = AdaptiveFlorenceAgent(Backend({"CAPTION_TO_PHRASE_GROUNDING": raw,
                                            "REGION_TO_DESCRIPTION": wrong})).inspect_target(None, "car")
    assert result.status == "incomplete"
    assert "region_description" not in result.observations
    assert result.calls[-1]["raw_output"] == wrong
    assert any("location tokens" in issue for issue in result.issues)


def test_inspect_target_opt_in_crop_fallback_respects_budget_and_reports_provenance():
    from PIL import Image

    raw = "car<loc_100><loc_200><loc_400><loc_500>"
    model = Backend({"CAPTION_TO_PHRASE_GROUNDING": raw, "REGION_TO_DESCRIPTION": "car<loc_1>",
                     "DETAILED_CAPTION": "a red car"})
    result = AdaptiveFlorenceAgent(model, max_calls=3).inspect_target(
        Image.new("RGB", (100, 100)), "car", allow_crop_fallback=True)
    assert result.status == "complete"
    assert [c["task"] for c in result.calls] == ["CAPTION_TO_PHRASE_GROUNDING", "REGION_TO_DESCRIPTION", "DETAILED_CAPTION"]
    assert result.calls[1]["validation_error"]
    assert result.calls[2]["image_crop"] == [10, 20, 41, 51]
    assert result.observations["region_description"]["source"] == "crop_caption_fallback"
    limited = AdaptiveFlorenceAgent(model, max_calls=2).inspect_target(
        Image.new("RGB", (100, 100)), "car", allow_crop_fallback=True)
    assert limited.status == "incomplete" and len(limited.calls) == 2


def test_inspect_region_uses_caller_box_without_relocalizing():
    model = Backend({"REGION_TO_DESCRIPTION": "car<loc_10><loc_20><loc_40><loc_50>"})
    result = AdaptiveFlorenceAgent(model, max_calls=1).inspect_region(None, [10, 20, 40, 50])
    assert model.calls == [("REGION_TO_DESCRIPTION", "<loc_10><loc_20><loc_40><loc_50>")]
    assert result.observations["provided_region"]["box"] == [10, 20, 40, 50]
    assert result.observations["region_description"]["text"] == "car"
    assert result.status == "complete"


def test_inspect_region_rejects_bad_boxes_before_calling_model():
    import pytest

    model = Backend({})
    agent = AdaptiveFlorenceAgent(model)
    for box in ([0, 0, 0, 10], [0, 0, 1000, 10], [0, True, 5, 10], [1, 2, 3]):
        with pytest.raises(ValueError):
            agent.inspect_region(None, box)
    assert model.calls == []

def test_florence_bfloat16_generate_casts_floating_pixels(monkeypatch):
    import torch
    from types import SimpleNamespace
    from florence_forge.core.backends.base_vlm import BaseVLMBackend
    from florence_forge.core.backends.florence2_backend import Florence2Backend

    backend = Florence2Backend(SimpleNamespace(use_lora=False, device="cpu"))
    monkeypatch.setattr(backend, "load", lambda: None)
    backend._model = SimpleNamespace(dtype=torch.bfloat16)
    seen = {}

    def generate(self, input_ids, pixel_values, attention_mask=None, **kwargs):
        seen["dtype"] = pixel_values.dtype
        seen["input_dtype"] = input_ids.dtype
        return input_ids

    monkeypatch.setattr(BaseVLMBackend, "generate", generate)
    backend.generate(torch.tensor([[1]]), torch.ones(1, 3, 2, 2))
    assert seen == {"dtype": torch.bfloat16, "input_dtype": torch.int64}

def test_routing_specific_and_generic_detection():
    model = Backend({"OD": "object<loc_1><loc_2><loc_3><loc_4>",
                     "CAPTION_TO_PHRASE_GROUNDING": "traffic light<loc_1><loc_2><loc_3><loc_4>"})
    agent = AdaptiveFlorenceAgent(model)
    agent.run(None, "find all objects")
    agent.run(None, "detect the traffic light")
    assert model.calls == [("OD", None), ("CAPTION_TO_PHRASE_GROUNDING", "traffic light")]


def test_route_description_sign_and_chinese_location():
    model = Backend({"DETAILED_CAPTION": "scene", "OCR_WITH_REGION": "stop",
                     "CAPTION_TO_PHRASE_GROUNDING": "车<loc_1><loc_2><loc_3><loc_4>"})
    agent = AdaptiveFlorenceAgent(model)
    agent.run(None, "what is in the picture?")
    agent.run(None, "what does the sign say?")
    agent.run(None, "车在哪里")
    assert model.calls == [("DETAILED_CAPTION", None), ("OCR_WITH_REGION", None),
                           ("CAPTION_TO_PHRASE_GROUNDING", "车")]
