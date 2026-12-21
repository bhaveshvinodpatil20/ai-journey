"""The same measurements for every model."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.labels import KEYS


def scores(truth: Sequence[int], guess: Sequence[int], rare: Sequence[str] = ()) -> dict:
    """Accuracy and macro-F1, and with `rare` also the average F1 of only those intents.

    macro-F1 is the average over the intents that occur in `truth`. An intent without any example
    can't be found, so it doesn't count: in the Hindi test that is `cooking_query`.
    """
    present = np.unique(truth)
    result = {
        "accuracy": accuracy_score(truth, guess),
        "macro_f1": f1_score(truth, guess, labels=present, average="macro", zero_division=0),
    }
    chosen = [KEYS.index(key) for key in rare if KEYS.index(key) in present]
    if chosen:
        result["rare_f1"] = f1_score(truth, guess, labels=chosen, average="macro", zero_division=0)
    return result


def confused_pairs(truth: Sequence[int], guess: Sequence[int], n: int = 10) -> pd.DataFrame:
    """The mistakes that happen most often: what it was, what the model said, and how often."""
    truth, guess = np.asarray(truth), np.asarray(guess)
    wrong = truth != guess
    pairs = pd.DataFrame({"was": truth[wrong], "said": guess[wrong]}).value_counts().head(n)
    pairs = pairs.reset_index(name="times")
    total = np.bincount(truth, minlength=len(KEYS))
    pairs["share"] = pairs.times / total[pairs.was]
    pairs["was"], pairs["said"] = [[KEYS[i] for i in pairs[side]] for side in ("was", "said")]
    return pairs


def spread(
    truth: Sequence[int], guess: Sequence[int], metric: str, draws: int = 1000
) -> tuple[float, float]:
    """Where 95% of the scores fall when we draw the test sentences again at random."""
    truth, guess, rng = np.asarray(truth), np.asarray(guess), np.random.default_rng(0)
    rows = rng.integers(0, len(truth), (draws, len(truth)))
    if metric == "accuracy":
        values = (truth[rows] == guess[rows]).mean(1)
    else:
        values = [scores(truth[r], guess[r])[metric] for r in rows]
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)
