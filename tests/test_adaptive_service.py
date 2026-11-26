"""Service contract and isolation tests for adaptive routing."""
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("PIL")
pytest.importorskip("multipart")

from fastapi.testclient import TestClient
from PIL import Image
from florence_forge.agentic import ModelRule, TaskModelRouter
from florence_forge.deployment.server import ModelServer


class GeneralBackend:
    def predict(self, images, **kwargs):
        return "general"


class Model:
    def __init__(self, name, state):
        self.name, self.state = name, state

    def predict_task(self, images, task_name, text_input=None, **kwargs):
        with self.state["guard"]:
            self.state["active"] += 1
            self.state["max_active"] = max(self.state["active"], self.state["max_active"])
            self.state["calls"].append((self.name, task_name, text_input))
        try:
            time.sleep(0.003)
            if task_name == "CAPTION_TO_PHRASE_GROUNDING":
                return self.name + "<loc_10><loc_20><loc_40><loc_50>"
            return self.name
        finally:
            with self.state["guard"]:
                self.state["active"] -= 1


def setup_server():
    state={"guard":threading.Lock(), "active":0, "max_active":0, "calls":[]}
    router=TaskModelRouter({"base":Model("base",state),"traffic":Model("traffic",state)},
            [ModelRule("CAPTION_TO_PHRASE_GROUNDING","traffic","traffic light")])
    return ModelServer(GeneralBackend(), adaptive_backend=router),state


def request(client, goal):
    buf=io.BytesIO()
    Image.new("RGB",(8,8),"white").save(buf,format="PNG")
    return client.post("/agentic/adaptive", files={"image":("image.png",buf.getvalue(),"image/png")},
                       data={"goal":goal})


def test_unconfigured_router_returns_503():
    with TestClient(ModelServer(GeneralBackend()).app) as client:
        assert request(client,"describe the image").status_code == 503


def test_routes_multi_task_and_refuses_unsupported():
    server,state=setup_server()
    with TestClient(server.app) as client:
        response=request(client,"locate the traffic light and describe the image")
        assert response.status_code==200
        data=response.json()
        assert data["status"]=="complete"
        assert [r["model"] for r in data["calls"]]==["traffic","base"]
        before=len(state["calls"])
        response=request(client,"compare the two objects")
        assert response.json()["status"]=="incomplete"
        assert response.json()["calls"]==[]
        assert len(state["calls"])==before


def test_concurrent_http_requests_use_one_router_lock(monkeypatch):
    monkeypatch.setenv("FLORENCE_AGENTIC_MAX_CONCURRENCY","8")
    server,state=setup_server()
    with TestClient(server.app) as client, ThreadPoolExecutor(max_workers=8) as pool:
        goals=["locate the traffic light","describe the image"]*8
        responses=list(pool.map(lambda goal:request(client,goal),goals))
    assert all(r.status_code==200 for r in responses)
    assert [r.json()["calls"][0]["model"] for r in responses]==["traffic","base"]*8
    assert state["max_active"]==1


def test_reject_general_engine_model_sharing():
    state={"guard":threading.Lock(),"active":0,"max_active":0,"calls":[]}
    model=Model("base",state)
    general=GeneralBackend()
    general.model=model
    router=TaskModelRouter({"base":model},[])
    with pytest.raises(ValueError,match="independent"):
        ModelServer(general,adaptive_backend=router)


def test_invalid_upload_returns_400():
    server,_=setup_server()
    with TestClient(server.app) as client:
        r=client.post("/agentic/adaptive",files={"image":("image.png",b"bad","image/png")},
                      data={"goal":"describe"})
        assert r.status_code==400


def test_create_server_passes_router_without_forwarding_to_engine(monkeypatch):
    from florence_forge.deployment import server as module

    seen={}
    class FakeEngine(GeneralBackend):
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(module, "InferenceEngine", FakeEngine)
    server,_=setup_server()
    result=module.create_server("model", adaptive_backend=server.adaptive_backend)
    assert result.adaptive_backend is server.adaptive_backend
    assert "adaptive_backend" not in seen


def test_blank_goal_is_rejected_without_inference():
    server,state=setup_server()
    with TestClient(server.app) as client:
        response=request(client,"   ")
    assert response.status_code==422
    assert state["calls"]==[]


def test_inspect_runs_grounding_then_native_region_description():
    server, state = setup_server()
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buf, format="PNG")
    with TestClient(server.app) as client:
        response = client.post("/agentic/inspect", files={"image": ("image.png", buf.getvalue(), "image/png")},
                               data={"target": "traffic light", "max_calls": "2"})
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "complete"
    assert [(call["task"], call["model"]) for call in result["calls"]] == [
        ("CAPTION_TO_PHRASE_GROUNDING", "traffic"), ("REGION_TO_DESCRIPTION", "base")]
    assert state["calls"][-1][2] == "<loc_10><loc_20><loc_40><loc_50>"


def test_inspect_fallback_is_opt_in_and_uses_the_predicted_crop():
    server, state = setup_server()
    router = server.adaptive_backend
    original = router.models["base"].predict_task

    def structured_region(images, task_name, text_input=None, **kwargs):
        if task_name == "REGION_TO_DESCRIPTION":
            return "traffic light<loc_10>"
        return original(images, task_name, text_input=text_input, **kwargs)

    router.models["base"].predict_task = structured_region
    buf = io.BytesIO()
    Image.new("RGB", (80, 80), "white").save(buf, format="PNG")
    with TestClient(server.app) as client:
        response = client.post("/agentic/inspect", files={"image": ("image.png", buf.getvalue(), "image/png")},
                               data={"target": "traffic light", "max_calls": "3", "crop_fallback": "true"})
    result = response.json()
    assert response.status_code == 200 and result["status"] == "complete"
    assert result["observations"]["region_description"]["source"] == "crop_caption_fallback"
    assert result["calls"][-1]["image_crop"] == [0, 1, 4, 5]


def test_inspect_region_accepts_explicit_box_and_rejects_invalid_input():
    server, state = setup_server()
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buf, format="PNG")
    with TestClient(server.app) as client:
        response = client.post("/agentic/inspect-region", files={"image": ("image.png", buf.getvalue(), "image/png")},
                               data={"box": "[10,20,40,50]", "max_calls": "1"})
        assert response.status_code == 200
        assert response.json()["observations"]["provided_region"]["box"] == [10, 20, 40, 50]
        before = len(state["calls"])
        invalid = client.post("/agentic/inspect-region", files={"image": ("image.png", buf.getvalue(), "image/png")},
                              data={"box": "[10,true,40,50]"})
        assert invalid.status_code == 422
        assert len(state["calls"]) == before
