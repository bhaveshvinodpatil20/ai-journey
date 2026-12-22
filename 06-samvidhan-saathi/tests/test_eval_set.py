"""Our 60 questions: the right mix, and every gold Article exists."""

import csv
from pathlib import Path

TESTS = Path(__file__).resolve().parent
DATA = TESTS.parent / "data"


def test_the_eval_set_is_complete_and_points_at_real_articles():
    with (TESTS / "qa_eval.csv").open(encoding="utf-8") as f:
        questions = list(csv.DictReader(f))
    with (DATA / "check.csv").open(encoding="utf-8") as f:
        articles = {r["article"] for r in csv.DictReader(f)} | {"Preamble"}
    in_scope = [q for q in questions if q["kind"] != "out_of_scope"]
    assert len(questions) == 60
    assert sum(q["lang"] == "en" for q in in_scope) == 40
    assert sum(q["lang"] == "hi" for q in in_scope) == 15
    assert len({q["id"] for q in questions}) == 60
    for q in in_scope:
        assert q["gold"] and set(q["gold"].split(";")) <= articles, q["id"]
    assert all(not q["gold"] for q in questions if q["kind"] == "out_of_scope")
