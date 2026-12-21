"""The demo page must prepare a sentence exactly like the Python code."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from transformers import BertTokenizer

from src.baselines import Vocabulary
from src.data import clean, load_hinglish
from src.labels import INTENTS

HERE = Path(__file__).parent
ODD = [
    "", "?!", "कल सुबह ६ बजे!", "आवा\u095b", "Alexa, MUMBAI का मौसम।", "बत्ती\u200dयाँ", "दुःख",
    "a_b-c'd", "पी.एम.", "  दो   शब्द ", "₹100", "சென்னை वानक्कम", "É ß ½",
]  # fmt: skip


@pytest.mark.skipif(not shutil.which("node"), reason="Node is not installed")
def test_browser_and_python_agree(tmp_path):
    ours = load_hinglish()
    texts = [*ODD, *ours.hinglish, *ours.devanagari]
    vocabulary = Vocabulary.build(ours.devanagari)
    # A small vocabulary of word pieces: some whole words, and all single letters except "z".
    letters = sorted(set("".join(map(clean, [*ours.hinglish, *ours.devanagari]))) - {" ", "z"})
    whole = sorted({w for text in ours.devanagari[::2] for w in clean(text).split()})
    parts = sorted({"##" + w[2:] for w in whole if len(w) > 3})
    pieces = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    pieces += dict.fromkeys([*letters, *("##" + c for c in letters), *whole, *parts])
    (tmp_path / "vocab.txt").write_text("\n".join(pieces), encoding="utf-8")
    tokenizer = BertTokenizer(str(tmp_path / "vocab.txt"), do_lower_case=False, strip_accents=False)
    scores = np.random.default_rng(0).normal(0, 3, 60)
    asked = {"texts": texts, "words": vocabulary.words, "pieces": pieces, "scores": scores.tolist()}
    (tmp_path / "in.json").write_text(json.dumps(asked), encoding="utf-8")
    command = ["node", HERE / "web_check.mjs", tmp_path / "in.json"]
    done = subprocess.run(command, capture_output=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    web = json.loads(done.stdout)

    assert web["clean"] == [clean(text) for text in texts]
    assert web["words"] == [vocabulary.encode(text) for text in texts]
    real = tokenizer([clean(text) for text in texts], truncation=True, max_length=64)["input_ids"]
    assert web["pieces"] == real
    assert any(1 in row for row in real)  # some words really are unknown

    share = np.exp(scores) / np.exp(scores).sum()
    assert [one["label"] for one in web["best"]] == np.argsort(-share)[:3].tolist()
    np.testing.assert_allclose([one["share"] for one in web["best"]], np.sort(share)[::-1][:3])


def test_page_has_the_same_names():
    shown = json.loads((HERE.parent / "app" / "labels.json").read_text(encoding="utf-8"))
    assert shown == [[key, *names] for key, names in INTENTS.items()]
