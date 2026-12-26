"""Checks the form of the blind set, never the engine: that is `python -m src.evaluate blind`."""

import json
from pathlib import Path

import pytest

from src.engine.intents import INTENTS, rows
from src.engine.schemes import SCHEMES, summaries

HERE = Path(__file__).parent
ROWS = [json.loads(x) for x in (HERE / "blind.jsonl").read_text("utf-8").splitlines() if x]
GOLDEN = (HERE.parent / "golden" / "golden.jsonl").read_text("utf-8").splitlines()


def test_ten_for_each_of_us():
    assert [row["id"] for row in ROWS] == [f"b{i:02d}" for i in range(1, 21)]
    assert [row["author"] for row in ROWS] == ["raj"] * 10 + ["bhavesh"] * 10


@pytest.mark.parametrize("row", ROWS, ids=[row["id"] for row in ROWS])
def test_a_finished_row_is_complete(row):
    if not row["input"].strip():
        pytest.skip("not written yet")
    assert row["label"] in INTENTS and row["language"] in ("hi", "hinglish")
    assert row["scheme"] in ("", *SCHEMES) and all(name in summaries() for name in row["cite"])
    assert row["refuse"] or row["cite"] or row["label"] in ("greeting", "leaf_check")


def test_no_blind_question_was_seen_before():
    seen = {row["text"] for row in rows()} | {json.loads(x)["input"] for x in GOLDEN if x}
    assert not {row["input"] for row in ROWS if row["input"]} & seen
