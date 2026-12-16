"""The predictor and the API with small untrained models: no download needed."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.cnn import CNN
from src.labels import CHARS
from src.numpy_mlp import MLP
from src.predictor import Predictor
from src.settings import Settings

IMAGE = Path(__file__).parent / "golden/files/1_ka.png"


@pytest.fixture(params=["mlp-numpy", "cnn"])
def predictor(request, tmp_path, monkeypatch):
    # Laid out like the Hub cache: .../<commit>/model.safetensors
    weights = tmp_path / "abc123" / "model.safetensors"
    weights.parent.mkdir()
    model = MLP(hidden=8) if request.param == "mlp-numpy" else CNN()
    model.save(weights, CHARS)
    monkeypatch.setattr("src.predictor.hf_hub_download", lambda *a, **k: str(weights))
    predictor = Predictor(Settings(model_repo="someone/something"))
    predictor.load()
    assert predictor.arch == request.param
    return predictor


def test_top3_is_sorted_and_complete(predictor):
    result = predictor.predict(IMAGE.read_bytes())
    scores = [guess["confidence"] for guess in result["top3"]]
    assert len(scores) == 3 and scores == sorted(scores, reverse=True)
    assert result["label"] == result["top3"][0]["label"] in CHARS
    assert {"label", "romanisation", "confidence"} <= result.keys()


def test_weights_for_other_characters_are_refused(tmp_path):
    MLP(hidden=8).save(tmp_path / "m.safetensors", CHARS[::-1])
    with pytest.raises(ValueError, match="different list"):
        Predictor(Settings()).build(str(tmp_path / "m.safetensors"))


def test_api_serves_the_model_and_its_version(predictor, monkeypatch):
    from api import main

    monkeypatch.setattr(main, "predictor", predictor)
    with TestClient(main.app) as client:
        assert client.get("/health").json()["model_loaded"] is True
        version = client.get("/version").json()
        assert version["model_commit"] == "abc123"
        assert version["architecture"] == predictor.arch
        body = client.post("/predict", files={"file": ("ka.png", IMAGE.read_bytes())}).json()
        assert len(body["prediction"]["top3"]) == 3


def test_api_explains_bad_pictures(predictor, monkeypatch):
    import io

    from PIL import Image

    from api import main

    blank = io.BytesIO()
    Image.new("L", (200, 200), 255).save(blank, "PNG")
    monkeypatch.setattr(main, "predictor", predictor)
    with TestClient(main.app) as client:
        send = lambda data: client.post("/predict", files={"file": ("x", data)})  # noqa: E731
        assert send(blank.getvalue()).status_code == 422
        assert send(b"not an image").status_code == 415
