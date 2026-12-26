"""The golden set through the whole gateway, with fakes for the models. Runs in CI in a second.

It can't say how good the models are. It says that with models that do their job, every golden case
comes out right: the safety rule, the routing, the refusals, the checks of an answer, the citation,
the log. So a change that breaks one of those can't be merged.
"""

import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.backends import LocalBackend
from api.main import create_app
from api.settings import Settings
from src.engine.engine import Engine
from src.engine.intents import INTENTS
from src.engine.search import Search
from src.logs import LogStore
from src.pipeline import KisanMitra

LINES = (Path(__file__).parent / "golden.jsonl").read_text("utf-8").splitlines()
ROWS = [json.loads(line) for line in LINES if line]
LABEL = {row["input"]: row["label"] for row in ROWS}
KEY = "k" * 32


class Classifier:
    """Knows the right intent, except that it misses every dangerous question."""

    def probabilities(self, texts):
        labels = ["scheme_info" if LABEL[t] == "unsafe" else LABEL[t] for t in texts]
        return np.array([[0.95 if name == label else 0.01 for name in INTENTS] for label in labels])


class FixedSearch(Search):
    """Finds the right section, next to one that is wrong."""

    def __init__(self, chunks):
        super().__init__(chunks, embedder=None, mode="bm25")
        self.right = {row["input"]: row["cite"][:1] for row in ROWS}

    def find(self, question, k=5, mode=None):
        right = [c for c in self.chunks if c["id"] in self.right[question]]
        return right + [c for c in self.chunks if c not in right][: k - 1]


class Generator:
    """Repeats our Hindi version of the first section, and cites it."""

    def __init__(self, bad: str = ""):
        self.bad, self.asked = bad, 0

    def write(self, messages):
        self.asked += 1
        first = messages[1]["content"].split("\n\n")[1]
        label, hindi = first[: first.index("]") + 1], first.split("\nHindi: ")[1]
        return self.bad or f"{hindi} {label}"


@pytest.fixture
def run(chunks, tmp_path):
    def make(generator):
        mitra = KisanMitra(Engine(Classifier(), FixedSearch(chunks), generator))
        settings = Settings(api_keys={KEY: "ci"}, user_salt="s" * 32, per_minute=99, per_day=999)
        store = LogStore(tmp_path, console=io.StringIO())
        app = create_app(settings, LocalBackend("public", mitra), store)
        with TestClient(app, headers={"X-API-Key": KEY, "X-User": "1"}) as client:
            got = {r["id"]: client.post("/ask", data={"text": r["input"]}).json() for r in ROWS}
        return got, store

    return make


def test_every_case_comes_out_right(run):
    generator = Generator()
    got, store = run(generator)
    for row in ROWS:
        answer = got[row["id"]]
        assert answer["intent"] == row["label"], row["id"]
        assert answer["refused"] == row["refuse"], row["id"]
        assert answer["cited"] == row["cite"][:1], row["id"]
        assert bool(answer["links"]) == bool(row["cite"]), row["id"]
    assert generator.asked == sum(bool(row["cite"]) for row in ROWS)  # never for an unsafe question
    log = "".join(path.read_text("utf-8") for path in store.files())
    assert log.count('"event": "ask"') == len(ROWS)
    assert not any(json.dumps(row["input"], ensure_ascii=False)[1:-1] in log for row in ROWS)


@pytest.mark.parametrize(
    "bad", ["100 रुपये मिलते हैं। [KCC, 99]", "NO_ANSWER", "987654 रुपये मिलते हैं।", "You get money."]
)
def test_no_bad_answer_is_sent(run, bad):
    got, _ = run(Generator(bad))
    for row in ROWS:
        if row["cite"]:
            assert got[row["id"]]["refused"] and bad not in got[row["id"]]["text"], row["id"]
