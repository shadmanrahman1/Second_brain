from unittest.mock import Mock

from appwrite.client import Client
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app


def test_health_endpoint_returns_ok():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200

    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "studymind-api"
    assert payload["vector_backend"] in {"astra", "qdrant"}


def test_optional_appwrite_routes_stay_local_without_configuration(monkeypatch):
    monkeypatch.setattr(settings, "appwrite_project_id", "")
    monkeypatch.setattr(settings, "appwrite_api_key", "")
    external_call = Mock(side_effect=AssertionError("Unexpected Appwrite request"))
    monkeypatch.setattr(Client, "call", external_call)

    client = TestClient(app)
    for route in ("/memories", "/billing/summary", "/artifacts/by-chat/demo"):
        assert client.get(route).status_code == 200

    external_call.assert_not_called()
