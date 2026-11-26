import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from florence_forge.agentic import AdaptiveFlorenceAgent, GroundingEvidencePolicy, ModelRule, TaskModelRouter


class Model:
    def __init__(self, name, shared=None):
        self.name = name
        self.shared = shared

    def predict_task(self, images, task_name, text_input=None, **kwargs):
        if self.shared is not None:
            with self.shared["guard"]:
                self.shared["active"] += 1
                self.shared["max_active"] = max(self.shared["active"], self.shared["max_active"])
            time.sleep(0.002)
            with self.shared["guard"]:
                self.shared["active"] -= 1
        if task_name == "CAPTION_TO_PHRASE_GROUNDING":
            return self.name + "<loc_1><loc_2><loc_3><loc_4>"
        return self.name


def build(base=None, specialized=None):
    return TaskModelRouter({"base":base or Model("base"), "traffic":specialized or Model("traffic")},
        [ModelRule("CAPTION_TO_PHRASE_GROUNDING", "traffic", "traffic light"),
         ModelRule("CAPTION_TO_PHRASE_GROUNDING", "traffic", "traffic lights")])


def test_exact_task_and_target_selection_and_trace():
    agent = AdaptiveFlorenceAgent(build())
    result = agent.run(None, "locate the traffic light and describe the image")
    assert [(c["task"], c["model"]) for c in result.calls] == [
        ("CAPTION_TO_PHRASE_GROUNDING", "traffic"), ("DETAILED_CAPTION", "base")]
    assert agent.run(None, "locate the traffic light pole").calls[0]["model"] == "base"
    assert build().route_for("CAPTION_TO_PHRASE_GROUNDING", "  TRAFFIC   LIGHT ") == "traffic"


def test_unknown_and_ambiguous_issues_abstain_without_model_call():
    agent = AdaptiveFlorenceAgent(build())
    for goal in ("what color is the car?", "compare the two objects", "Where is the woman?",
                 "Where is that table standing on?", "why is it here?"):
        result = agent.run(None, goal)
        assert result.status == "incomplete"
        assert result.calls == []


def test_explicit_target_allows_requested_where_localization():
    result = AdaptiveFlorenceAgent(build()).run(None, "where is it?", target="traffic light")
    assert result.calls[0]["model"] == "traffic"


def test_concurrent_requests_are_serialized_and_not_misrouted():
    shared = {"active":0, "max_active":0, "guard":threading.Lock()}
    router = build(Model("base", shared), Model("traffic", shared))
    with ThreadPoolExecutor(max_workers=12) as pool:
        targets = ["traffic light", "cup"] * 20
        outputs = list(pool.map(lambda target: router.predict_task(None, "CAPTION_TO_PHRASE_GROUNDING",
                                                                    text_input=target), targets))
    assert all(out.startswith("traffic" if target == "traffic light" else "base")
               for target, out in zip(targets, outputs))
    assert shared["max_active"] == 1


def test_rejects_shared_models_and_duplicate_rules():
    model=Model("shared")
    with pytest.raises(ValueError, match="distinct"):
        build(model, model)
    with pytest.raises(ValueError, match="duplicate"):
        TaskModelRouter({"base":model}, [ModelRule("OD","base"), ModelRule("OD","base")])
    backend=SimpleNamespace(_model=object())
    one = Model("one")
    two = Model("two")
    one._backend = backend
    two._backend = backend
    with pytest.raises(ValueError, match="backend"):
        build(one,two)


def test_failure_does_not_leak_lock():
    class Failing(Model):
        def predict_task(self, *args, **kwargs):
            raise RuntimeError("offline")
    agent=AdaptiveFlorenceAgent(build(Model("base"),Failing("traffic")))
    assert agent.run(None,"locate the traffic light").status=="incomplete"
    result=agent.run(None,"describe the image")
    assert result.status=="complete" and result.calls[0]["model"]=="base"


def test_selective_evidence_adds_nonoverlapping_boxes_and_records_models():
    class Boxes(Model):
        def predict_task(self, images, task_name, text_input=None, **kwargs):
            return ("light<loc_100><loc_100><loc_200><loc_200>"
                    if self.name == "traffic" else
                    "light<loc_300><loc_300><loc_400><loc_400>")
    agent = AdaptiveFlorenceAgent(build(Boxes("base"), Boxes("traffic")),
                                  grounding_evidence=GroundingEvidencePolicy("traffic light", "base"))
    result = agent.run(None, "locate the traffic light")
    assert [c["model"] for c in result.calls] == ["traffic", "base"]
    assert result.observations["grounding"]["count"] == 2
    assert result.observations["grounding"]["evidence"]["decision"] == "acquired"


def test_selective_evidence_reserves_budget_and_keeps_primary_on_failure():
    class Failure(Model):
        def predict_task(self, images, task_name, text_input=None, **kwargs):
            if task_name == "CAPTION_TO_PHRASE_GROUNDING":
                raise RuntimeError("offline")
            return "scene"
    agent = AdaptiveFlorenceAgent(build(Failure("base"), Model("traffic")), max_calls=2,
                                  grounding_evidence=GroundingEvidencePolicy("traffic light", "base"))
    result = agent.run(None, "locate the traffic light and describe the image")
    assert [c["task"] for c in result.calls] == ["CAPTION_TO_PHRASE_GROUNDING", "DETAILED_CAPTION"]
    assert result.observations["grounding"]["evidence"]["decision"] == "budget_reserved"
    assert result.observations["description"] == "scene"
    result = agent.run(None, "locate the traffic light")
    assert result.status == "incomplete"
    assert result.observations["grounding"]["count"] == 1
    assert result.observations["grounding"]["evidence"]["decision"] == "failed"


def test_selective_evidence_is_opt_in_target_specific_and_rejects_same_model():
    router = build()
    with pytest.raises(ValueError, match="differ"):
        AdaptiveFlorenceAgent(router, grounding_evidence=GroundingEvidencePolicy("traffic light", "traffic"))
    agent = AdaptiveFlorenceAgent(router, grounding_evidence=GroundingEvidencePolicy("traffic light", "base"))
    assert len(agent.run(None, "locate the traffic lights").calls) == 1
    assert len(AdaptiveFlorenceAgent(router).run(None, "locate the traffic light").calls) == 1


def test_selective_evidence_abstains_on_empty_and_rejects_malformed_secondary():
    class Output(Model):
        def __init__(self, output):
            self.output = output

        def predict_task(self, images, task_name, text_input=None, **kwargs):
            return self.output

    policy = GroundingEvidencePolicy("traffic light", "base")
    empty = AdaptiveFlorenceAgent(build(Output("unused"), Output("")), grounding_evidence=policy)
    result = empty.run(None, "locate the traffic light")
    assert len(result.calls) == 1
    assert result.observations["grounding"]["count"] is None
    assert result.observations["grounding"]["evidence"]["decision"] == "primary_empty"
    bad = AdaptiveFlorenceAgent(build(Output("<loc_1>"), Model("traffic")), grounding_evidence=policy)
    result = bad.run(None, "locate the traffic light")
    assert result.status == "incomplete"
    assert result.observations["grounding"]["count"] == 1
    assert result.observations["grounding"]["evidence"]["decision"] == "invalid"


def test_explicit_model_calls_share_router_lock():
    shared = {"active": 0, "max_active": 0, "guard": threading.Lock()}
    router = build(Model("base", shared), Model("traffic", shared))
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: router.predict_with_model("base", None, "OD"), range(20)))
    assert shared["max_active"] == 1
