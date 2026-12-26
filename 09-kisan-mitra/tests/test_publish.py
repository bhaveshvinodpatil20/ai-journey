"""What may be published, and that the check before an upload really stops the rest."""

import importlib.util
import json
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
    names = {f"{r['scheme']}, {r['section']}": r["source"] for r in schemes.sections()}
    return [
        {
            "id": name,
            "document": key,
            "text": f"official text of {name} " * 5,
            "hindi": hindi[name],
            "scheme": name.split(", ")[0],
            "section": name,
            "title": name,
            "title_hi": "",
        }
        for name, key in names.items()
    ]


def test_every_source_has_terms_and_only_open_ones_are_public():
    public = {key for key, row in schemes.sources().items() if row["public"] == "yes"}
    assert public == {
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
