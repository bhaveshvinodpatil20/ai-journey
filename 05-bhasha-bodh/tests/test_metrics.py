import pytest

from src.labels import KEYS
from src.metrics import confused_pairs, scores, spread


def test_macro_f1_ignores_intents_without_examples():
    truth, guess = [0, 0, 1, 1], [0, 0, 1, 2]
    result = scores(truth, guess, rare=[KEYS[1], KEYS[5]])
    assert result["accuracy"] == 0.75
    assert result["macro_f1"] == pytest.approx((1 + 2 / 3) / 2)  # not divided by 3 or 60
    assert result["rare_f1"] == pytest.approx(2 / 3)  # intent 5 doesn't occur
    assert "rare_f1" not in scores(truth, guess, rare=[KEYS[5]])


def test_most_common_mistake_comes_first():
    pairs = confused_pairs([3, 3, 3, 3, 4], [5, 5, 3, 6, 4])
    assert pairs.iloc[0].to_dict() == {"was": KEYS[3], "said": KEYS[5], "times": 2, "share": 0.5}
    assert len(pairs) == 2


def test_spread_holds_the_score():
    truth, guess = [0, 1, 2, 3] * 25, [0, 1, 2, 0] * 25
    for metric in ("accuracy", "macro_f1"):
        low, high = spread(truth, guess, metric, draws=100)
        assert low < scores(truth, guess)[metric] < high
