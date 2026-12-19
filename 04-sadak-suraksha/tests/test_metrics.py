import numpy as np
import pytest

from src.metrics import (
    Boxes,
    best_threshold,
    detection_scores,
    iou,
    match,
    precision_recall,
    resampled_map50,
)


def some(boxes, labels, scores=None):
    return Boxes(
        np.array(boxes, float).reshape(-1, 4),
        np.array(labels, int),
        None if scores is None else np.array(scores, float),
    )


NOTHING, NO_GUESS = some([], []), some([], [], [])
ONE = [0.1, 0.1, 0.5, 0.5]


def test_iou():
    a = np.array([[0, 0, 0.2, 0.2]])
    b = np.array([[0, 0, 0.2, 0.2], [0.1, 0, 0.3, 0.2], [0.5, 0.5, 1, 1]])
    np.testing.assert_allclose(iou(a, b), [[1, 1 / 3, 0]])


def test_perfect_and_empty_guesses():
    truth = [some([ONE, [0.6, 0.6, 0.9, 0.9]], [0, 3]), NOTHING]
    perfect = [some(truth[0].xyxy, truth[0].label, [0.9, 0.8]), NO_GUESS]
    scores = detection_scores(truth, perfect)
    assert scores["map50"] == pytest.approx(1) and scores["map"] == pytest.approx(1)
    assert np.isnan(scores["ap50"]).tolist() == [False, True, True, False]  # nothing to find
    assert detection_scores(truth, [NO_GUESS, NO_GUESS])["map50"] == 0


def test_a_sloppy_box_counts_at_half_but_not_at_the_stricter_limits():
    sloppy = [some([[0.1, 0.1, 0.5, 0.38]], [0], [0.9])]  # IoU 0.7
    scores = detection_scores([some([ONE], [0])], sloppy)
    assert scores["map50"] == pytest.approx(1)
    assert scores["map"] == pytest.approx(0.45, abs=0.051)  # passes 0.5 to 0.65 or 0.7, of ten


def test_wrong_class_and_second_box_on_the_same_damage_are_mistakes():
    truth = some([ONE], [3])
    m = match(truth, some([ONE, ONE, ONE], [3, 3, 0], [0.9, 0.8, 0.95]))
    assert m.right.tolist() == [True, False, False]
    assert m.found.tolist() == [True]


def test_false_alarms_on_a_clean_road_cost_precision():
    truth = [some([ONE], [3]), NOTHING]
    guesses = [some([ONE], [3], [0.6]), some([ONE], [3], [0.9])]
    assert detection_scores(truth, guesses)["map50"] == pytest.approx(0.5)
    assert precision_recall(truth, guesses, 0.5) == (0.5, 1)
    assert precision_recall(truth, guesses, 0.5, label=0) == (0, 0)
    assert precision_recall(truth, guesses, 0.7) == (0, 0)


def test_threshold_and_resampling():
    rng = np.random.default_rng(0)
    truth, good, bad = [], [], []
    for _ in range(40):
        corner = rng.uniform(0, 0.5, 2)
        box = [*corner, *(corner + 0.3)]
        truth.append(some([box], [0]))
        noise = [0.8, 0.8, 0.95, 0.95]
        good.append(some([box, noise], [0, 0], [0.9, 0.2]))
        bad.append(some([box, noise], [0, 0], [0.2, 0.9]))
    threshold, f1 = best_threshold(truth, good)
    assert 0.2 < threshold <= 0.9 and f1 == 1
    spread = resampled_map50(truth, {"good": good, "bad": bad}, draws=5)
    assert (spread["good"] == 1).all() and (spread["bad"] < 1).all()
    again = resampled_map50(truth, {"bad": bad}, draws=5)
    assert (again["bad"] == spread["bad"]).all()
