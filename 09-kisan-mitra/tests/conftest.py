"""Fakes for the models, so that these tests need no weights and none of the official texts."""

import sys
from pathlib import Path

import numpy as np
import pytest

# Make this project's `src` and `app` importable from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.engine.intents import INTENTS  # noqa: E402
from src.engine.schemes import SCHEMES, summaries  # noqa: E402


@pytest.fixture
def chunks() -> list[dict]:
    """Every section, with our own Hindi in the place of the official text."""
    result = []
    for name, hindi in summaries().items():
        scheme, section = next((s, name[len(s) + 2 :]) for s in SCHEMES if name.startswith(s))
        result.append(
            {
                "id": name, "scheme": scheme, "section": section, "title": section,
                "title_hi": "", "note": "", "hindi": hindi, "text": hindi,
                "url": f"https://example.gov.in/{scheme}",
            }
        )  # fmt: skip
    return result


class FakeClassifier:
    def __init__(self, intent: str, chance: float = 0.9):
        rest = (1 - chance) / (len(INTENTS) - 1)
        self.row = [chance if name == intent else rest for name in INTENTS]

    def probabilities(self, texts):
        return np.array([self.row] * len(texts))


class FakeGenerator:
    def __init__(self, text: str):
        self.text, self.prompts = text, []

    def write(self, messages):
        self.prompts.append(messages)
        return self.text


@pytest.fixture
def fake():
    return type("Fake", (), {"classifier": FakeClassifier, "generator": FakeGenerator})
