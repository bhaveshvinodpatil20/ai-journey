"""The Hindi part of MASSIVE, and our own Hinglish test set.

python -m src.data
"""

import re
import unicodedata
from functools import cache
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from src.labels import KEYS

REPO = "AmazonScience/massive"
REVISION = "ed58ac423a2f4121720918bf5301577edce4ffd3"  # the Hub's Parquet copy, 2026-12-21
SPLITS = {"train": "train", "dev": "validation", "test": "test"}  # our name: the name on the Hub
HINGLISH = Path(__file__).resolve().parents[1] / "tests" / "hinglish_test.csv"

SLOT = re.compile(r"\[(\w+) : ([^\]]*)\]")
DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def clean(text: str) -> str:
    """One way to write each sentence. `app/bhasha.js` does exactly the same."""
    # NFC: "ज़" can be one character or two (ज and a dot). Afterwards it is always two.
    text = unicodedata.normalize("NFC", text).lower().translate(DIGITS)
    # Zero-width characters are invisible, but they would make two words out of one spelling.
    text = re.sub("[\u200b-\u200d\ufeff]", "", text)
    text = re.sub(r"[^\w\s\u0900-\u0963\u0971-\u097f]|_", " ", text)
    return " ".join(text.split())


def parse_slots(annotated: str) -> tuple[list[str], list[str]]:
    """'[time : नौ बजे] जगा दो' -> ['नौ', 'बजे', 'जगा', 'दो'], ['B-time', 'I-time', 'O', 'O']"""
    words, tags, end = [], [], 0
    for match in SLOT.finditer(annotated):
        before = annotated[end : match.start()].split()
        name, inside = match.group(1), match.group(2).split()
        words += before + inside
        tags += ["O"] * len(before) + [f"{'I' if i else 'B'}-{name}" for i in range(len(inside))]
        end = match.end()
    rest = annotated[end:].split()
    return words + rest, tags + ["O"] * len(rest)


@cache
def load(split: str) -> pd.DataFrame:
    """The official split, with the columns id, text, annotated, label and intent."""
    file = f"hi-IN/{SPLITS[split]}/0000.parquet"
    path = hf_hub_download(REPO, file, repo_type="dataset", revision=REVISION)
    rows = pd.read_parquet(path, columns=["id", "utt", "annot_utt", "intent"])
    rows.columns = ["id", "text", "annotated", "label"]
    return rows.assign(intent=[KEYS[label] for label in rows.label])


@cache
def load_hinglish() -> pd.DataFrame:
    """Our 120 sentences: two for each intent, in Latin letters and the same in Devanagari."""
    rows = pd.read_csv(HINGLISH)
    return rows.assign(label=[KEYS.index(intent) for intent in rows.intent])


def count_intents() -> pd.DataFrame:
    """How often each intent occurs in each split, the rarest in training first."""
    counts = pd.DataFrame({split: load(split).intent.value_counts() for split in SPLITS})
    return counts.reindex(KEYS).fillna(0).astype(int).sort_values(["train", "test"])


def rarest(n: int = 10) -> list[str]:
    return list(count_intents().index[:n])


if __name__ == "__main__":
    print(count_intents().to_string())
    print("rarest:", ", ".join(rarest()))
