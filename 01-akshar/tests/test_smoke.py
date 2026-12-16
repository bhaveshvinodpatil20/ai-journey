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
    response = client.post("/predict", files={"file": ("sample", b"123")})
    assert response.status_code == 503


def test_predict_returns_the_prediction(client, monkeypatch):
    from api import main

    monkeypatch.setattr(main.predictor, "predict", lambda inputs: {"got": len(inputs)})
    body = client.post("/predict", files={"file": ("sample", b"123")}).json()
    assert body["prediction"] == {"got": 3}
    assert body["latency_ms"] >= 0


def test_predict_rejects_large_files(client, monkeypatch):
    from api import main

    monkeypatch.setattr(main, "settings", main.Settings(max_upload_mb=0))
    response = client.post("/predict", files={"file": ("sample", b"123")})
    assert response.status_code == 413
