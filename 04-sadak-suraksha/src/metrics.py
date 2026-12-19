"""How good are the boxes? Average precision as in the COCO benchmark, and a closer look at errors.

A box counts as right if it has the right class and overlaps a real one enough. "Enough" is measured
as IoU, the shared area divided by the area of both together:

    mAP@0.5        an IoU of 0.5 is enough: did it find the damage?
    mAP@0.5:0.95   the average over ten limits from 0.5 to 0.95: is the box also in the right place?

Boxes are [x1, y1, x2, y2] in shares of the photo, from 0 to 1. Stretching a photo doesn't change
any IoU, so both models can be compared although they look at different sizes.
"""

import contextlib
import io
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from src.labels import DAMAGE

MOST = 100  # boxes per photo that count, as in COCO


@dataclass(frozen=True)
class Boxes:
    """Real or predicted boxes of one photo."""

    xyxy: np.ndarray  # n x 4
    label: np.ndarray  # n
    score: np.ndarray | None = None  # n, only for predictions

    def __len__(self) -> int:
        return len(self.label)

    def keep(self, which: np.ndarray) -> "Boxes":
        score = None if self.score is None else self.score[which]
        return Boxes(self.xyxy[which], self.label[which], score)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in `a` with every box in `b`."""
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.prod(np.clip(high - low, 0, None), axis=2)
    area_a, area_b = (np.prod(x[:, 2:] - x[:, :2], axis=1) for x in (a, b))
    return shared / np.maximum(area_a[:, None] + area_b[None] - shared, 1e-12)


def _table(truth: Sequence[Boxes], guesses: Sequence[Boxes], limits: np.ndarray) -> COCOeval:
    """Match every guess with the real boxes. This is the slow part."""
    coco, found = COCO(), COCO()
    real = [
        (photo, box, label)
        for photo, boxes in enumerate(truth)
        for box, label in zip(boxes.xyxy * 1000, boxes.label, strict=True)
    ]
    best = []
    for photo, boxes in enumerate(guesses):
        top = np.argsort(-boxes.score, kind="stable")[: MOST * len(DAMAGE)]
        best += [
            (photo, box, label, score)
            for box, label, score in zip(
                boxes.xyxy[top] * 1000, boxes.label[top], boxes.score[top], strict=True
            )
        ]
    for target, rows in ((coco, real), (found, best)):
        target.dataset = {
            "images": [{"id": i} for i in range(len(truth))],
            "categories": [{"id": c} for c in range(len(DAMAGE))],
            "annotations": [
                {
                    "id": k,
                    "image_id": photo,
                    "category_id": int(label),
                    "bbox": [box[0], box[1], box[2] - box[0], box[3] - box[1]],
                    "area": (box[2] - box[0]) * (box[3] - box[1]),
                    "iscrowd": 0,
                }
                | ({"score": float(rest[0])} if rest else {})
                for k, (photo, box, label, *rest) in enumerate(rows, start=1)
            ],
        }
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
        found.createIndex()
        result = COCOeval(coco, found, "bbox")
        result.params.iouThrs = limits
        result.params.areaRng, result.params.areaRngLbl = [[0, 1e10]], ["all"]
        result.params.maxDets = [MOST]
        result.evaluate()
    return result


def _average_precision(result: COCOeval) -> np.ndarray:
    """One number for each IoU limit and class. A class without a single real box gives nan."""
    with contextlib.redirect_stdout(io.StringIO()):
        result.accumulate()
    precision = result.eval["precision"][:, :, :, 0, 0]  # limit x recall x class
    return np.where(precision[:, 0] < 0, np.nan, precision.mean(1))


def detection_scores(truth: Sequence[Boxes], guesses: Sequence[Boxes]) -> dict:
    """mAP@0.5 and mAP@0.5:0.95, plus both for every class (`ap50` and `ap`)."""
    ap = _average_precision(_table(truth, guesses, np.linspace(0.5, 0.95, 10)))
    return {
        "map50": float(np.nanmean(ap[0])),
        "map": float(np.nanmean(ap)),
        "ap50": ap[0],
        "ap": ap.mean(0),
    }


def resampled_map50(
    truth: Sequence[Boxes], models: dict[str, Sequence[Boxes]], draws=200, seed=0
) -> dict[str, np.ndarray]:
    """mAP@0.5 on `draws` random re-draws of the photos: how much of a score is luck?

    Every model sees the same re-draws, so the *difference* between two models can be read off too.
    """
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(truth), (draws, len(truth)))
    out = {}
    for name, guesses in models.items():
        result = _table(truth, guesses, np.array([0.5]))
        per_class = np.array(result.evalImgs, dtype=object).reshape(len(DAMAGE), len(truth))
        scores = []
        for pick in picks:
            result.evalImgs = per_class[:, pick].ravel().tolist()
            scores.append(np.nanmean(_average_precision(result)))
        out[name] = np.array(scores)
    return out


@dataclass(frozen=True)
class Matches:
    """What became of each box in one photo."""

    right: np.ndarray  # for each guess: does it match a real box of its class?
    found: np.ndarray  # for each real box: was it found?


def match(truth: Boxes, guess: Boxes, limit=0.5) -> Matches:
    """Give every guess, best score first, the real box of its class that it overlaps most."""
    right, found = np.zeros(len(guess), bool), np.zeros(len(truth), bool)
    if len(guess) and len(truth):
        overlap = iou(guess.xyxy, truth.xyxy)
        overlap[guess.label[:, None] != truth.label[None]] = 0
        for g in np.argsort(-guess.score, kind="stable"):
            free = np.where(found, 0, overlap[g])
            t = free.argmax()
            if free[t] >= limit:
                right[g] = found[t] = True
    return Matches(right, found)


def precision_recall(
    truth: Sequence[Boxes], guesses: Sequence[Boxes], threshold: float, label: int | None = None
) -> tuple[float, float]:
    """If we only show boxes with at least this score: how many are right, how many are found?"""
    right = shown = found = real = 0
    for t, g in zip(truth, guesses, strict=True):
        g = g.keep(g.score >= threshold)
        if label is not None:
            t, g = t.keep(t.label == label), g.keep(g.label == label)
        m = match(t, g)
        right, shown = right + m.right.sum(), shown + len(g)
        found, real = found + m.found.sum(), real + len(t)
    return right / max(shown, 1), found / max(real, 1)


def best_threshold(truth: Sequence[Boxes], guesses: Sequence[Boxes]) -> tuple[float, float]:
    """The score limit with the highest F1, and that F1. Choose it on the validation photos."""
    steps = np.arange(0.05, 0.95, 0.05)
    f1 = []
    for step in steps:
        p, r = precision_recall(truth, guesses, step)
        f1.append(2 * p * r / max(p + r, 1e-12))
    return float(steps[np.argmax(f1)]), float(max(f1))
