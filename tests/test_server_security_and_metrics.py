"""Tests for ModelServer optional API key authentication and /metrics endpoint."""

from unittest.mock import MagicMock

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from florence_forge.deployment.server import ModelServer  # noqa: E402


def _make_mock_engine() -> MagicMock:
    engine = MagicMock()
    engine.predict.return_value = {"<OD>": {"bboxes": [], "labels": []}}
    engine.predict_batch.return_value = [{"<OD>": {"bboxes": [], "labels": []}}]
    engine.get_model_info.return_value = {"model_name": "mock-florence2", "device": "cpu"}
    return engine


@pytest.mark.unit
def test_server_metrics_and_open_default():
    server = ModelServer(_make_mock_engine())
    client = TestClient(server.app)

    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.json()["endpoints"]["metrics"] == "/metrics"

    pred_resp = client.post(
        "/predict",
        json={"data": [[1.0, 2.0]], "format": "array", "task_prompt": "<OD>"},
    )
    assert pred_resp.status_code == 200

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "text/plain" in metrics_resp.headers["content-type"]
    body = metrics_resp.text
    assert "florence_forge_requests_total 1" in body
    assert "florence_forge_requests_success_total 1" in body
    assert "florence_forge_requests_failed_total 0" in body


@pytest.mark.unit
def test_server_api_key_auth_enforced_when_configured():
    server = ModelServer(_make_mock_engine(), api_key="secret-token")
    client = TestClient(server.app)

    # / and /health remain accessible without authentication
    assert client.get("/").status_code == 200
    assert client.get("/health").status_code == 200

    # Protected endpoints reject missing or wrong keys
    assert client.get("/stats").status_code == 401
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"X-API-Key": "wrong"}).status_code == 401

    # Accepts X-API-Key and Authorization: Bearer
    assert client.get("/stats", headers={"X-API-Key": "secret-token"}).status_code == 200
    assert (
        client.get("/metrics", headers={"Authorization": "Bearer secret-token"}).status_code == 200
    )


@pytest.mark.unit
def test_server_api_key_from_env(monkeypatch):
    monkeypatch.setenv("FLORENCE_FORGE_API_KEY", "env-secret")
    server = ModelServer(_make_mock_engine())
    client = TestClient(server.app)

    assert client.get("/stats").status_code == 401
    assert client.get("/stats", headers={"X-API-Key": "env-secret"}).status_code == 200
