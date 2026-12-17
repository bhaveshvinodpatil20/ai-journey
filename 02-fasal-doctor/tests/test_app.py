"""The demo app and the predictor. No trained weights and no downloads needed."""

import runpy
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.models import save_model
from src.predictor import ModelNotReadyError, Predictor
from src.scratch_cnn import ScratchCNN
from src.settings import Settings

APP = Path(__file__).resolve().parents[1] / "app"
EXAMPLE = APP / "examples" / "4-tomato.jpg"


@pytest.fixture
def app(tmp_path, monkeypatch):
    """The app with a model that has random weights."""
    torch.manual_seed(0)
    save_model(ScratchCNN().eval(), tmp_path / "model.safetensors")
    monkeypatch.setenv("MODEL_REPO", str(tmp_path))
    monkeypatch.setenv("FEEDBACK_PATH", str(tmp_path / "feedback.jsonl"))
    return runpy.run_path(str(APP / "app.py"), run_name="smoke")


def test_photo_in_answer_out(app):
    top3, heatmap, status, guess = app["check"](Image.open(EXAMPLE))
    assert len(top3) == 3 and all(" / " in name for name in top3)  # English / Hindi
    assert heatmap.shape == (128, 128, 3)
    assert "Not sure" in status  # random weights can't be sure
    assert guess["confidence"] == pytest.approx(max(top3.values()))


def test_no_photo(app):
    top3, heatmap, status, guess = app["check"](None)
    assert top3 is heatmap is guess is None and "photo" in status


def test_the_warnings_are_there(app):
    assert "Krishi Vigyan Kendra" in app["NOTE"] and "कृषि विज्ञान केंद्र" in app["NOTE"]
    assert "3 in 10" in app["LIMITS"]
    assert len(app["EXAMPLES"]) == 4


def test_feedback_keeps_no_photo(app, tmp_path):
    assert "Thank you" in app["send_feedback"]({"key": "corn_healthy", "confidence": 0.5}, True)
    assert "corn_healthy at 0.50" in (tmp_path / "feedback.jsonl").read_text("utf-8")
    assert app["send_feedback"](None, True) == "Check a photo first."


def test_predictor_without_a_model():
    with pytest.raises(ModelNotReadyError):
        Predictor(Settings(model_repo="")).load()
    with pytest.raises(ModelNotReadyError):
        Predictor(Settings()).predict(b"")


def test_predictor_refuses_a_file_that_is_no_image(tmp_path):
    save_model(ScratchCNN().eval(), tmp_path / "model.safetensors")
    predictor = Predictor(Settings(model_repo=str(tmp_path)))
    predictor.load()
    with pytest.raises(OSError):
        predictor.predict(b"not an image")
