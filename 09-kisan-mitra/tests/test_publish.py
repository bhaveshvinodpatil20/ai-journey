"""What may be published, and that the check before an upload really stops the rest."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

from src.engine import schemes

PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("deploy", PROJECT / "app" / "deploy.py")
deploy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deploy)


@pytest.fixture
def everything():
    hindi = schemes.summaries()
    public = schemes.public_sources()
    names = {f"{r['scheme']}, {r['section']}": r["source"] for r in schemes.sections()}
    return [
        {
            "id": name,
            "document": key,
            "text": f"official text of {name} " * 5,
            "hindi": hindi[name] if key in public else f"निजी पाठ: {name}, सिर्फ परीक्षण के लिए",
            "scheme": name.split(", ")[0],
            "section": name,
            "title": name,
            "title_hi": "",
        }
        for name, key in names.items()
    ]


def test_every_source_has_terms_and_only_open_ones_are_public():
    assert schemes.public_sources() == {
        "pib_pmkisan", "pib_pmfby", "kcc_rbi", "kcc_pib", "shc_pib_2020", "shc_pib_2025"
    }  # fmt: skip
    for row in schemes.sources().values():
        assert row["terms_url"].startswith("https://") and row["link"].startswith("https://")


def test_the_public_index_is_the_default(everything, tmp_path, monkeypatch):
    path = tmp_path / "chunks.jsonl"
    schemes.save([*everything, everything[0] | {"id": "no source", "document": ""}], path)
    monkeypatch.delenv("KISAN_INDEX", raising=False)
    chunks = schemes.load(path=path)
    names = {chunk["id"] for chunk in chunks if not chunk.get("withheld")}
    pointers = [chunk for chunk in chunks if chunk.get("withheld")]
    assert len(pointers) == 46 and not any(c["text"] or c["hindi"] for c in pointers)
    assert len(names) == 19 and "PM-KISAN, Status" in names and "PM-KISAN, 2" not in names
    assert "no source" not in names
    monkeypatch.setenv("KISAN_INDEX", "private")
    assert len(schemes.load(path=path)) == 66
    with pytest.raises(ValueError):
        schemes.load("all", path)


def test_the_check_before_the_upload(everything, tmp_path):
    (tmp_path / "index").mkdir()
    index = tmp_path / "index" / "chunks.jsonl"
    schemes.save(schemes.publishable(everything) + schemes.pointers(everything), index)
    assert deploy.problems(tmp_path, everything) == []
    private = next(c for c in everything if c["id"] == "PMFBY, 5.1")
    index.write_text(index.read_text("utf-8") + json.dumps(private) + "\n", "utf-8")
    assert any("PMFBY, 5.1" in text for text in deploy.problems(tmp_path, everything))
    index.unlink()
    (tmp_path / "notes.md").write_text(private["hindi"], "utf-8")
    (tmp_path / "x.py").write_text("token = 'hf_" + "a" * 30 + "'", "utf-8")
    found = " ".join(deploy.problems(tmp_path, everything))
    assert "notes.md has text of PMFBY, 5.1" in found and "x.py looks like" in found


def test_the_private_hindi_is_not_in_git():
    ignored = (PROJECT.parent / ".gitignore").read_text("utf-8").splitlines()
    assert "**/data/private/" in ignored
    assert not (schemes.DATA / "schemes" / "hindi.csv").exists()


def test_the_public_index_needs_no_private_file(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(schemes, "PRIVATE_HINDI", tmp_path / "missing.csv")
    monkeypatch.setattr(schemes, "fetch", lambda row: asked.append(row["key"]))
    monkeypatch.setattr(schemes, "document_text", lambda key, path: "")
    monkeypatch.setattr(schemes, "cut", lambda text, start, end: "official text")
    monkeypatch.setattr(schemes, "fingerprint", lambda text: "")
    rows = [row | {"sha256": ""} for row in schemes.sections()]
    monkeypatch.setattr(schemes, "sections", lambda: rows)
    chunks = schemes.build("public")
    assert asked and set(asked) <= schemes.public_sources()
    assert sum(bool(chunk["text"]) for chunk in chunks) == 19
    assert all(bool(chunk["hindi"]) == bool(chunk["text"]) for chunk in chunks)
    with pytest.raises(FileNotFoundError, match="not in git"):
        schemes.build("private")


def test_the_markers_quote_nothing():
    places = [row[side] for row in schemes.sections() for side in ("start", "end")]
    assert all(re.fullmatch(r"\d+:[0-9a-f]{12}", place) for place in places)


def test_a_section_is_cut_out_by_its_markers():
    text = "1. One apple. 2. Two pears here. 3. Three plums here."
    start, end = schemes.mark("2. Two"), schemes.mark("here.")
    assert schemes.cut(text, start, end) == "2. Two pears here."
    with pytest.raises(ValueError, match="not found"):
        schemes.cut(text, schemes.mark("4. Four"), end)
