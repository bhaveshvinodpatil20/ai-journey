"""Where a speech model goes wrong: names, numbers, English words, noise."""

import csv
from collections import Counter
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd

from src.normalize_hi import normalize_hi

WORD_GROUPS = Path(__file__).resolve().parents[1] / "data" / "word_groups.csv"
GROUPS = ("name", "english", "number", "other")


@cache
def word_groups() -> dict[str, str]:
    """The names and the English words (in Devanagari) of the FLEURS test, picked by hand."""
    with open(WORD_GROUPS, encoding="utf-8", newline="") as file:
        return {row["word"]: row["group"] for row in csv.DictReader(file)}


def group_of(word: str) -> str:
    if any(c.isdigit() for c in word):
        return "number"
    if word.isascii():
        return "english"
    return word_groups().get(word, "other")


def aligned(reference: str, prediction: str):
    """Pairs of (word said, word written). None stands for a missing or an extra word."""
    result = jiwer.process_words(normalize_hi(reference), normalize_hi(prediction))
    said, written = result.references[0], result.hypotheses[0]
    for part in result.alignments[0]:
        left = said[part.ref_start_idx : part.ref_end_idx]
        right = written[part.hyp_start_idx : part.hyp_end_idx]
        for i in range(max(len(left), len(right))):
            yield left[i] if i < len(left) else None, right[i] if i < len(right) else None


def recall_by_group(references: Sequence[str], predictions: Sequence[str]) -> pd.DataFrame:
    """How many of the words that were said were written exactly right, for each group."""
    total, right = Counter(), Counter()
    for reference, prediction in zip(references, predictions, strict=True):
        for said, written in aligned(reference, prediction):
            if said is not None:
                total[group_of(said)] += 1
                right[group_of(said)] += said == written
    rows = {g: {"words": total[g], "right": right[g] / total[g]} for g in GROUPS if total[g]}
    return pd.DataFrame(rows).T.astype({"words": int})


def confusions(references: Sequence[str], predictions: Sequence[str]) -> Counter:
    """How often one word was written as another."""
    return Counter(
        pair
        for reference, prediction in zip(references, predictions, strict=True)
        for pair in aligned(reference, prediction)
        if None not in pair and pair[0] != pair[1]
    )


def chrf(references: Sequence[str], predictions: Sequence[str], longest: int = 6) -> float:
    """Quality of a translation, 0 to 1 (chrF2): how many groups of 1 to 6 characters agree.

    Unlike words, characters also give credit for "transferred" against "transfer".
    """
    scores = []
    for n in range(1, longest + 1):
        same = said = written = 0
        for reference, prediction in zip(references, predictions, strict=True):
            left, right = (
                Counter(text[i : i + n] for i in range(len(text) - n + 1))
                for text in ("".join(t.lower().split()) for t in (reference, prediction))
            )
            same += (left & right).total()
            said += left.total()
            written += right.total()
        precision, recall = same / max(written, 1), same / max(said, 1)
        scores.append(5 * precision * recall / max(4 * precision + recall, 1e-9))
    return sum(scores) / longest


def is_stuck(text: str) -> bool:
    """Is it a loop, such as "the news of the news of the news of ..."?"""
    words = text.lower().split()
    return len(words) > 20 and len(set(words)) < len(words) / 3


def add_noise(audio: np.ndarray, snr_db: float, seed: int = 42) -> np.ndarray:
    """Mix in "pink" noise, like rain or a fan. At 0 dB it is as strong as the voice."""
    shape = np.fft.rfft(np.random.default_rng(seed).standard_normal(len(audio)))
    frequency = np.arange(len(shape))
    noise = np.fft.irfft(shape / np.sqrt(np.maximum(frequency, 1)), len(audio))
    wanted = np.mean(audio**2) / 10 ** (snr_db / 10)
    mixed = audio + noise * np.sqrt(wanted / np.mean(noise**2))
    return (mixed / max(1.0, np.abs(mixed).max())).astype(np.float32)
