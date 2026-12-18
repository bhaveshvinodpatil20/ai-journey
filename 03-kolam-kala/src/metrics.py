"""Is it a kolam, is it a different one every time, and is it a new one?

All pictures here are numbers from 0 (floor) to 1 (rice flour), n x 64 x 64. The rules are those of
`kolam_gen.py`:

1. **symmetry:** a quarter turn changes nothing,
2. **closed loops:** no line has a loose end,
3. **dot grid:** every dot is on the grid, and none is missing.

A picture is *valid* if it follows all three without a single mistake. We fixed this before we
trained a model.
"""

from dataclasses import dataclass

import numpy as np
import torch
from scipy import ndimage
from skimage.morphology import skeletonize

from src.kolam_gen import BOARD, DOTS, PITCH, SHAPES, SIDE, allowed, codes, draw

GRID = SIDE / 2 - 0.5 + PITCH * (np.arange(DOTS) - DOTS // 2)  # pixel rows and columns of the dots
TOUCHING = np.ones((3, 3), bool)  # pixels that meet at a corner belong together
DOT_AREA = 12  # pixels. Our dots have 4, and the smallest loop around a dot has about 30.


@dataclass(frozen=True)
class Report:
    """One row per picture."""

    symmetry: np.ndarray  # share of the sides that stay the same after a quarter turn
    loose_ends: np.ndarray  # how many line ends
    dot_grid: np.ndarray  # 1 if the dots are exactly where they should be
    overlap: np.ndarray  # with the same kolam, drawn cleanly. Blurry lines make it smaller
    boards: np.ndarray  # what we read from the picture, as in kolam_gen.py

    @property
    def valid(self) -> np.ndarray:
        return (self.symmetry == 1) & (self.loose_ends == 0) & (self.dot_grid == 1)


def check(pictures: np.ndarray) -> Report:
    boards, overlap = read(pictures)
    dot_grid, loose = dots_and_lines(pictures > 0.5)
    return Report(side_symmetry(boards), loose, dot_grid, overlap, boards)


# ------------------------------------------------------------- 1. symmetry


def _corners(kind: str):
    """For every side between two dots: its place on the board, and the 6 x 7 pixels around it."""
    for a in range(DOTS):
        for b in range(DOTS - 1):
            row, column = int(GRID[a] - 2.5), int(GRID[b] + PITCH / 2 - 3)
            where = (slice(None), slice(row, row + 6), slice(column, column + 7))
            if kind == "beside":
                yield (2 * a, 2 * b + 1), where
            else:
                yield (2 * b + 1, 2 * a), (where[0], where[2], where[1])


def _crossing() -> tuple[np.ndarray, np.ndarray]:
    """What a side looks like when two lines cross there, and when they turn back."""
    dots, sides = allowed("square")
    place, where = next(_corners("beside"))
    looks = []
    for is_open in (True, False):
        # The average over all choices for the other sides nearby.
        rng = np.random.default_rng(0)
        boards = dots | (sides & (rng.random((500, BOARD, BOARD)) < 0.6))
        boards[(slice(None), *place)] = is_open
        looks.append(draw(boards)[where].mean(0) / 255)
    return looks[0], looks[1]


def read(pictures: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The kolam that comes closest to each picture: its board, and how well the two overlap.

    Every side is compared with a crossing and with two lines that turn back. Then we draw the
    result in each of our three shapes and keep the shape that fits best.
    """
    crossing, turning = _crossing()
    look, middle = crossing - turning, (crossing + turning) / 2
    is_open = np.zeros((len(pictures), BOARD, BOARD), bool)
    for kind in ("beside", "below"):
        for place, where in _corners(kind):
            patch = pictures[where] if kind == "beside" else pictures[where].transpose(0, 2, 1)
            is_open[(slice(None), *place)] = ((patch - middle) * look).sum((1, 2)) > 0
    best = np.full(len(pictures), -1.0)
    boards = np.zeros_like(is_open)
    for shape in SHAPES:
        dots, sides = allowed(shape)
        tried = dots | (sides & is_open)
        score = _overlap(pictures, draw(tried) / 255)
        better = score > best
        boards[better], best[better] = tried[better], score[better]
    return boards, best


def _overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """1 if two pictures are the same, 0 if no pixel is lit in both."""
    return 1 - np.abs(a - b).sum((1, 2)) / np.maximum((a + b).sum((1, 2)), 1e-9)


def side_symmetry(boards: np.ndarray) -> np.ndarray:
    """Of all sides between two dots, how many give the same answer after a quarter turn?"""
    turned = np.rot90(boards, axes=(1, 2))
    out = np.empty(len(boards))
    for shape in SHAPES:
        dots, sides = allowed(shape)
        mine = (boards[:, ::2, ::2] == dots[::2, ::2]).all((1, 2))
        out[mine] = (boards[mine] == turned[mine])[:, sides].mean(1)
    return out


# ------------------------------------------------ 2. loops and 3. dot grid


def dots_and_lines(lit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How well the dots sit on the grid, from 0 to 1, and how many loose ends the lines have."""
    n = len(lit)
    tall = np.pad(lit, ((0, 0), (1, 1), (1, 1))).reshape(n * (SIDE + 2), SIDE + 2)
    parts, count = ndimage.label(tall, TOUCHING)
    numbers = np.arange(1, count + 1)
    area = ndimage.sum_labels(tall, parts, numbers)
    row, column = np.array(ndimage.center_of_mass(tall, parts, numbers)).reshape(-1, 2).T
    picture = (row // (SIDE + 2)).astype(int)
    row, column = row - picture * (SIDE + 2) - 1, column - 1

    small = area <= DOT_AREA
    a, b = (np.abs(v[:, None] - GRID).argmin(1) for v in (row, column))
    on_grid = small & (np.hypot(row - GRID[a], column - GRID[b]) <= 1)

    # Dots that are there, against the dots that each shape asks for. Keep the best shape.
    there = np.zeros((n, DOTS, DOTS), bool)
    there[picture[on_grid], a[on_grid], b[on_grid]] = True
    blobs = np.bincount(picture[small], minlength=n)
    score = np.zeros(n)
    for shape in SHAPES:
        wanted = allowed(shape)[0][::2, ::2]
        right = (there & wanted).sum((1, 2))
        score = np.maximum(score, 2 * right / (blobs + wanted.sum()))

    # Everything that is not a dot on the grid is line. Thin it to one pixel and look for ends.
    is_dot = np.concatenate([[False], on_grid])
    thin = skeletonize(tall & ~is_dot[parts])
    neighbours = ndimage.convolve(thin.astype(int), TOUCHING.astype(int), mode="constant") - 1
    ends = (thin & (neighbours <= 1)).reshape(n, -1).sum(1)
    return score, ends


# ------------------------------------------------- different, and new ones


def distinct(report: Report) -> int:
    """How many different valid kolams there are. Turned and mirrored copies count once."""
    return len(set(codes(report.boards[report.valid])))


def in_training(report: Report, training: set[bytes]) -> np.ndarray:
    """Is this exact kolam, turned or mirrored or not, in the training set?"""
    return np.array([code in training for code in codes(report.boards)])


def pairwise_distance(pictures: np.ndarray) -> float:
    """The average distance between two pictures of a set: 0 if the model draws only one kolam."""
    flat = torch.from_numpy(pictures.reshape(len(pictures), -1)).float()
    return torch.pdist(flat).mean().item()


def nearest(pictures: np.ndarray, training: np.ndarray, size: int = 250):
    """For each picture the closest training picture: how far away it is, and its row number.

    The training set should hold mirrored copies too, so that a mirrored copy is found as well.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    known = torch.from_numpy(training.reshape(len(training), -1)).to(device).float()
    asked = torch.from_numpy(pictures.reshape(len(pictures), -1)).to(device).float()
    found = [torch.cdist(part, known).min(1) for part in asked.split(size)]
    return tuple(torch.cat(part).cpu().numpy() for part in zip(*found, strict=True))


def kernel_distance(a: np.ndarray, b: np.ndarray) -> float:
    """KID: how different two sets of features are. 0 means no difference, up to some noise."""
    x, y = torch.from_numpy(a).double(), torch.from_numpy(b).double()

    def alike(p, q):
        return (p @ q.T / p.shape[1] + 1) ** 3

    def without_self(k):
        return (k.sum() - k.trace()) / (len(k) * (len(k) - 1))

    return (without_self(alike(x, x)) + without_self(alike(y, y)) - 2 * alike(x, y).mean()).item()
