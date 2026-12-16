"""Fast checks on the labels, the committed split and the preprocessing. No dataset needed."""

import csv
import gzip
import io
from collections import Counter

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.data import SPLITS, labels_of
from src.labels import CHARS, FOLDERS, ROMAN
from src.preprocess import NoInkError, preprocess, preprocess_bytes


def test_there_are_46_different_classes():
    assert len(set(FOLDERS)) == len(set(CHARS)) == len(set(ROMAN)) == 46


def test_split_is_stratified_and_complete():
    with gzip.open(SPLITS, "rt", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len({row["path"] for row in rows}) == len(rows) == 92_000
    count = Counter((row["split"], labels_of([row["path"]])[0]) for row in rows)
    assert {count["val", c] for c in range(46)} == {200}
    assert {count["test", c] for c in range(46)} == {300}
    assert min(count["train", c] for c in range(46)) >= 1450


def drawing(size=(400, 300), ink=0, paper=255, at=(60, 40)) -> Image.Image:
    """A tall L shape, off centre."""
    image = Image.new("L", size, paper)
    x, y = at
    ImageDraw.Draw(image).line([(x, y), (x, y + 160), (x + 80, y + 160)], fill=ink, width=14)
    return image


def test_preprocess_centres_and_scales():
    out = preprocess(drawing())
    assert out.shape == (32, 32) and out.dtype == np.float32
    assert 0 <= out.min() and out.max() == 1
    rows, cols = np.flatnonzero((out > 0.2).any(1)), np.flatnonzero((out > 0.2).any(0))
    assert rows[0] == 2 and rows[-1] == 29  # 28 pixels tall with a 2 pixel margin
    assert abs(cols[0] - (31 - cols[-1])) <= 1  # centred left to right


def test_position_and_ink_colour_do_not_matter():
    same = preprocess(drawing())
    np.testing.assert_allclose(preprocess(drawing(at=(250, 90))), same, atol=0.02)
    np.testing.assert_allclose(preprocess(drawing(ink=255, paper=0)), same, atol=0.02)
    np.testing.assert_allclose(preprocess(drawing(ink=60, paper=190)), same, atol=0.05)


def test_transparent_sketch_is_put_on_white_paper():
    sketch = Image.new("RGBA", (400, 300), (0, 0, 0, 0))
    sketch.paste((0, 0, 0, 255), mask=Image.fromarray(255 - np.asarray(drawing())))
    data = io.BytesIO()
    sketch.save(data, "PNG")
    np.testing.assert_allclose(preprocess_bytes(data.getvalue()), preprocess(drawing()), atol=0.02)


def test_blank_picture_is_refused():
    with pytest.raises(NoInkError):
        preprocess(Image.new("L", (300, 300), 255))
