"""Fast checks that need no model weights: the app imports, and it shows answers safely."""

import runpy
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
APP = runpy.run_path(str(PROJECT / "app" / "app.py"), run_name="smoke")

CHUNKS = [
    {"chunk_id": "17", "article": "17", "title": "Abolition of Untouchability", "part": "III",
     "part_title": "FUNDAMENTAL RIGHTS", "clauses": "", "notes": [],
     "text": "Untouchability is abolished."},
    {"chunk_id": "21A", "article": "21A", "title": "Right to education", "part": "III",
     "part_title": "FUNDAMENTAL RIGHTS", "clauses": "", "notes": ["Ins. by the 86th Amendment."],
     "text": "The State shall provide free and compulsory education <to all children>."},
]  # fmt: skip


def test_app_imports():
    assert "demo" in APP


def test_citations_become_links_and_html_is_escaped():
    html = APP["link_citations"]("It is abolished [Art. 17]. <script>x</script> [Art. 243-I]")
    assert '<a href="#src-17">[Art. 17]</a>' in html
    assert '<a href="#src-243-I">[Art. 243-I]</a>' in html
    assert "<script>" not in html and "&lt;script&gt;" in html


def test_sources_put_the_cited_article_first_and_open():
    html = APP["sources"](CHUNKS, cited=["21A"])
    assert html.index("Article 21A") < html.index("Article 17")
    assert '<details open id="src-21A">' in html
    assert '<details id="src-17">' in html
    assert "&lt;to all children&gt;" in html  # the quoted text is escaped too
    assert "Ins. by the 86th Amendment." in html


def test_empty_and_long_questions_are_turned_away():
    assert "Type a question first" in APP["ask"]("  ", APP["QUOTE"])
    assert "one short question" in APP["ask"]("x" * 400, APP["QUOTE"])
