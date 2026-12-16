"""Model quality on the golden set. README.md in this folder explains how to run it."""

import json
from pathlib import Path

import pytest

from src.predictor import Predictor
from src.settings import Settings

HERE = Path(__file__).parent
MIN_SCORE = 0.80  # TODO: use the number from "Success criteria" in the project README
ROWS = [
    json.loads(line)
    for line in (HERE / "golden.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]


def score(prediction, row) -> float:
    """Score one prediction from 0 (wrong) to 1 (right)."""
    potholes = [box for box in prediction["boxes"] if box["label"] == "pothole"]
    return float(len(potholes) == row["label"])  # cracks are ignored here


def test_golden_rows_are_complete():
    assert len({row["id"] for row in ROWS}) == len(ROWS), "ids must be unique"
    for row in ROWS:
        missing = {"id", "input", "label", "source", "licence"} - row.keys()
        assert not missing, f"{row['id']} has no {missing}"
        assert (HERE / row["input"]).is_file(), f"{row['id']}: {row['input']} is missing"


def test_model_meets_minimum_quality():
    if not ROWS:
        pytest.skip("golden.jsonl is empty: add labelled rows first")
    settings = Settings.from_env()
    if not settings.model_repo:
        pytest.skip("no weights: set MODEL_REPO and MODEL_VERSION to run this test")
    predictor = Predictor(settings)
    predictor.load()
    scores = {
        row["id"]: score(predictor.predict((HERE / row["input"]).read_bytes()), row) for row in ROWS
    }
    mean = sum(scores.values()) / len(scores)
    worst = sorted(scores, key=scores.get)[:5]
    assert mean >= MIN_SCORE, f"mean score {mean:.3f} is below {MIN_SCORE}, worst rows: {worst}"
