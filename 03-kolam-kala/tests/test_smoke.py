"""Fast checks that need no model weights: the app imports and the API answers."""

import runpy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT = Path(__file__).resolve().parents[1]


@pytest.fixture
def client(monkeypatch):
    from api import main

    monkeypatch.setattr(main, "predictor", main.Predictor(main.Settings()))
    with TestClient(main.app) as client:
        yield client


def test_app_imports():
    app = runpy.run_path(str(PROJECT / "app" / "app.py"), run_name="smoke")
    assert "demo" in app


def test_health_and_version(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": False}
    assert "model_version" in client.get("/version").json()


def test_predict_says_when_there_is_no_model(client):
    response = client.post("/predict", json={"input": "test"})
    assert response.status_code == 503


def test_predict_returns_the_prediction(client, monkeypatch):
    from api import main

    monkeypatch.setattr(main.predictor, "predict", lambda inputs: {"got": inputs})
    body = client.post("/predict", json={"input": "test"}).json()
    assert body["prediction"] == {"got": "test"}
    assert body["latency_ms"] >= 0


def test_predict_rejects_empty_input(client):
    assert client.post("/predict", json={"input": ""}).status_code == 422
