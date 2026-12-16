"""The demo app's own logic, with a stand-in for the model."""

import json
import runpy
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

APP = Path(__file__).resolve().parents[1] / "app" / "app.py"


@pytest.fixture
def app():
    app = runpy.run_path(str(APP), run_name="smoke")
    guesses = [("क", "ka", 0.6), ("फ", "pha", 0.3), ("व", "va", 0.1)]
    top3 = [dict(zip(("label", "romanisation", "confidence"), g, strict=True)) for g in guesses]
    app["predictor"].model = lambda image: None  # counts as loaded
    app["predictor"].predict = lambda data: {**top3[0], "top3": top3}
    return app


def test_drawing_gives_three_guesses_and_a_warning_when_unsure(app):
    drawing = Image.new("RGB", (320, 320), "white")
    ImageDraw.Draw(drawing).line([(60, 60), (200, 250)], fill="black", width=18)
    top3, status, last = app["read_drawing"]({"composite": drawing})
    assert list(top3) == ["क  (ka)", "फ  (pha)", "व  (va)"]
    assert "check it by eye" in status
    assert last["label"] == "क"


def test_nothing_drawn_yet(app):
    assert app["read_drawing"](None)[0] is None


def test_feedback_keeps_the_guess_and_the_answer(app, tmp_path, monkeypatch):
    path = tmp_path / "feedback.jsonl"
    monkeypatch.setenv("FEEDBACK_PATH", str(path))
    app["send_feedback"](None, True, None)
    assert not path.exists()  # there was nothing to rate
    app["send_feedback"]({"label": "क", "confidence": 0.6}, False, "फ")
    row = json.loads(path.read_text(encoding="utf-8"))
    assert row["helpful"] is False
    assert row["comment"] == "read as क at 0.60, should be फ"
