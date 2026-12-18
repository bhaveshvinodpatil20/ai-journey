"""The rule check must pass every real kolam, and notice every kind of mistake."""

import numpy as np
import pytest

from src.kolam_gen import GeneratorSettings, allowed, codes, draw, generate
from src.metrics import (
    GRID,
    check,
    distinct,
    in_training,
    kernel_distance,
    nearest,
    pairwise_distance,
)


@pytest.fixture(scope="module")
def kolams():
    return generate(GeneratorSettings(count=200))


@pytest.fixture
def pictures(kolams):
    return kolams.images / 255


def test_real_kolams_pass_and_are_read_without_a_mistake(kolams, pictures):
    report = check(pictures)
    assert report.valid.all()
    assert (report.boards == kolams.boards).all() and report.overlap.min() > 0.999


def test_a_cut_line_has_two_loose_ends(pictures):
    """Cut the line above the middle dot, or the crossing that is there instead."""
    middle = int(GRID[3] - 0.5)
    pictures[:, middle - 4 : middle - 1, middle : middle + 2] = 0
    report = check(pictures)
    assert (report.loose_ends >= 2).mean() > 0.95 and not report.valid.any()
    assert (report.dot_grid == 1).all()


def test_one_wrong_side_breaks_the_symmetry(kolams):
    boards = kolams.boards.copy()
    boards[:, 6, 7] ^= True
    report = check(draw(boards) / 255)
    assert (report.symmetry < 1).all() and not report.valid.any()
    assert (report.loose_ends == 0).all()  # it is still made of closed loops


def test_a_missing_or_moved_dot_is_noticed(pictures):
    at = slice(int(GRID[3] - 1.5), int(GRID[3] + 2.5))
    pictures[:, at, at] = 0
    missing = check(pictures)
    assert (missing.dot_grid < 1).all() and not missing.valid.any()
    pictures[:, at.start + 1 : at.start + 3, at.start + 2 : at.start + 4] = 1
    moved = check(pictures)
    assert (moved.dot_grid < 1).all() and not moved.valid.any()


def test_empty_full_and_noisy_pictures_are_not_valid():
    noise = np.random.default_rng(0).random((4, 64, 64))
    for pictures in (np.zeros((4, 64, 64)), np.ones((4, 64, 64)), noise):
        report = check(pictures)
        assert not report.valid.any() and distinct(report) == 0


def test_distinct_and_in_training(kolams, pictures):
    copies = np.concatenate([pictures[:10], pictures[:10, :, ::-1]])
    report = check(copies)
    assert distinct(report) == 10
    known = in_training(report, set(codes(kolams.boards[:5])))
    assert known.tolist() == ([True] * 5 + [False] * 5) * 2


def test_distances(pictures):
    assert pairwise_distance(np.repeat(pictures[:1], 5, axis=0)) == pytest.approx(0, abs=1e-3)
    assert pairwise_distance(pictures) > 5
    distance, row = nearest(pictures[40:60], pictures)
    assert row.tolist() == list(range(40, 60)) and distance.max() < 0.1


def test_kernel_distance_sees_a_shift():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 400, 16))
    assert abs(kernel_distance(a, b)) < 0.05 < kernel_distance(a, b + 0.5)


def test_shapes_are_told_apart():
    for shape in ("square", "cut corners", "octagon"):
        dots, sides = allowed(shape)
        report = check(draw((dots | sides)[None]) / 255)
        assert report.valid.all() and (report.boards[0] == (dots | sides)).all()
