"""HTTP contract tests for synchronous and streaming Agentic routes."""

import io
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("PIL")
pytest.importorskip("multipart")

from fastapi.testclient import TestClient
from PIL import Image

from florence_forge.deployment.server import ModelServer


class FakeInferenceBackend:
    def predict(self, images, task_prompt=None, text_input=None, **kwargs):
        if task_prompt == "<OD>":
            return "bird<loc_10><loc_20><loc_30><loc_40>"
        return "a photo"


def _image_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def _client() -> TestClient:
    return TestClient(ModelServer(FakeInferenceBackend()).app)


def _request_data() -> dict:
    return {
        "goal": "describe the scene",
        "max_steps": "2",
        "max_retries": "0",
    }


def test_agentic_run_matches_declared_response_contract():
    response = _client().post(
        "/agentic/run",
        files={"image": ("test.png", _image_bytes(), "image/png")},
        data=_request_data(),
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert isinstance(payload["plan"], list)
    assert isinstance(payload["transcript"], str)
    assert payload["steps"]
    step = payload["steps"][0]
    assert step["tool_call"]["task_name"]
    assert "parsed" in step
    assert "transcript" in step


def test_agentic_stream_emits_named_events_and_complete_done_result():
    response = _client().post(
        "/agentic/stream",
        files={"image": ("test.png", _image_bytes(), "image/png")},
        data=_request_data(),
    )

    assert response.status_code == 200, response.text
    assert "event: plan\n" in response.text
    assert "event: step\n" in response.text
    assert "event: done\n" in response.text

    frames = [frame for frame in response.text.split("\n\n") if frame]
    done_frame = next(frame for frame in frames if frame.startswith("event: done\n"))
    data_line = next(line for line in done_frame.splitlines() if line.startswith("data:"))
    payload = json.loads(data_line[len("data:") :].strip())
    result = payload["result"]
    assert result["steps"]
    assert isinstance(result["state"], dict)
    assert isinstance(result["transcript"], str)


def test_agentic_upload_limit_is_enforced(monkeypatch):
    monkeypatch.setenv("FLORENCE_AGENTIC_MAX_UPLOAD_BYTES", "16")
    response = _client().post(
        "/agentic/run",
        files={"image": ("test.png", _image_bytes(), "image/png")},
        data=_request_data(),
    )
    assert response.status_code == 413


def test_default_server_verifies_native_detection():
    response = _client().post(
        "/agentic/run", files={"image": ("bird.png", _image_bytes(), "image/png")},
        data={"goal": "detect objects", "max_steps": "1", "max_retries": "0"},
    )
    assert response.status_code == 200
    step = response.json()["steps"][0]
    assert step["verified"] and step["parsed"]["n_boxes"] == 1
