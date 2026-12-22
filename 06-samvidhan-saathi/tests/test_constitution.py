"""Fast checks of the text cleaning, the comparison and the chunks: no PDF or download needed."""

import csv
from pathlib import Path

from src.constitution import (
    NOTE_START,
    clean,
    diff,
    heading,
    make_chunks,
    normalise,
    split_clauses,
    verdict,
)

TESTS = Path(__file__).resolve().parent
DATA = TESTS.parent / "data"


def test_clean_drops_marks_and_brackets():
    marked = "the interests of ⟨4⟩[the sovereignty and integrity of India or] public order ⟨2⟩***."
    assert (
        clean(marked)
        == "the interests of the sovereignty and integrity of India or public order * * *."
    )


def test_normalise_reads_hub_and_official_marks_alike():
    hub = "(c) to form associations or unions 2[or co-operative societies];"
    official = "(c) to form associations or unions ⟨2⟩[or co-operative societies];"
    assert normalise(hub) == normalise(official)
    assert diff(hub, official)[0] == 1.0


def test_verdict_names_what_the_hub_copy_got_wrong():
    official = "No person shall be deprived of his life or personal liberty."
    assert verdict("21", official, official) == "same"
    omitted = "Omitted by the Constitution (Forty-fourth Amendment) Act, 1978."
    assert (
        verdict("31", "Omitted.", omitted)
        == "Hub copy: says only 'Omitted', not by which amendment"
    )
    assert verdict(
        "21", "No person shall be 2 deprived of his life or personal liberty.", official
    ) == ("Hub copy: stray footnote numbers")
    long_official = official + " This clause is longer in the official text than in the copy."
    assert verdict("21", official, long_official) == "Hub copy: words or clauses missing"


def test_footnotes_start_in_three_ways():
    for line in ["1. Ins. by the Constitution", "1.Ins. by the Constitution", "1 Subs. by the"]:
        assert NOTE_START.match(line).group(1) == "1"
    assert NOTE_START.match("⟨*⟩Cl. (4) shall stand substituted")
    assert not NOTE_START.match("(1) No person shall")


def test_long_articles_are_cut_at_clauses():
    text = " ".join(f"({i}) " + "word " * 60 + "end." for i in range(1, 6))
    assert len(split_clauses(text)) == 5
    article = {
        "article": "19",
        "title": "Protection of certain rights",
        "part": "III",
        "part_title": "FUNDAMENTAL RIGHTS",
        "text_marked": text,
        "notes": ["Ins. by the Constitution (First Amendment) Act, 1951."],
    }
    chunks = make_chunks(article, max_chars=700)
    assert len(chunks) > 1
    assert [c["chunk_id"] for c in chunks][:2] == ["19#1", "19#2"]
    assert chunks[0]["clauses"].startswith("1")
    assert all(len(c["text"]) <= 700 for c in chunks)
    assert heading(chunks[0]).startswith("Article 19, clauses (1")


def test_short_articles_stay_whole():
    article = {
        "article": "21",
        "title": "Protection of life and personal liberty",
        "part": "III",
        "part_title": "FUNDAMENTAL RIGHTS",
        "text_marked": "No person shall be deprived of his life or personal liberty.",
        "notes": [],
    }
    (chunk,) = make_chunks(article)
    assert chunk["chunk_id"] == "21"
    assert heading(chunk) == (
        "Article 21. Protection of life and personal liberty (Part III: Fundamental Rights)."
    )


def test_every_article_was_checked():
    with (DATA / "check.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 506
    assert not [r for r in rows if r["verdict"] == "not found in the official PDF"]
