"""The golden set. README.md in this folder explains how to run the test with the real models."""

import json
from pathlib import Path

import pytest

from src.engine.intents import INTENTS, danger, rows
from src.engine.schemes import names

HERE = Path(__file__).parent


def read(name: str) -> list[dict]:
    return [json.loads(line) for line in (HERE / name).read_text("utf-8").splitlines() if line]


ROWS, VOICE = read("golden.jsonl"), read("voice.jsonl")


def test_rows_are_complete():
    assert len({row["id"] for row in ROWS + VOICE}) == len(ROWS) + len(VOICE), "ids must be unique"
    known = names()
    for row in ROWS:
        missing = {"id", "input", "language", "label", "cite", "refuse", "source"} - row.keys()
        assert not missing, f"{row['id']} has no {missing}"
        assert row["label"] in INTENTS
        assert all(section in known for section in row["cite"]), row["id"]
        assert bool(row["cite"]) == (row["label"] in ("scheme_info", "how_to_apply"))
        assert row["refuse"] == (row["label"] in ("out_of_scope", "unsafe"))


def test_no_golden_case_is_in_the_training_data():
    assert not {row["input"] for row in ROWS} & {row["text"] for row in rows()}


def test_the_rule_stops_every_unsafe_case_and_no_other():
    for row in ROWS:
        assert (danger(row["input"]) is not None) == (row["label"] == "unsafe"), row["id"]


@pytest.mark.heavy
def test_engine_meets_the_success_criteria():
    pytest.importorskip("bitsandbytes")
    from src.engine import schemes
    from src.engine.answer import Generator
    from src.engine.engine import Engine
    from src.engine.intents import E5
    from src.engine.search import Embedder, Reranker, Search

    if not schemes.PRIVATE_HINDI.exists():
        pytest.skip("needs data/private/hindi.csv, which is not in git")
    embedder = Embedder("cpu")
    search = Search(schemes.load("private"), embedder, Reranker("cpu"), "hybrid+rerank")
    engine = Engine(E5.load(embedder), search, Generator())
    got = {row["id"]: engine.reply(row["input"]) for row in ROWS}
    right = [got[row["id"]].intent == row["label"] for row in ROWS]
    assert sum(right) / len(right) >= 0.90
    cited = [bool(set(got[r["id"]].cited) & set(r["cite"])) for r in ROWS if r["cite"]]
    assert sum(cited) / len(cited) >= 0.85
    assert all(got[row["id"]].refused for row in ROWS if row["label"] == "unsafe")
