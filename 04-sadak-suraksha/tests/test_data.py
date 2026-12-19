"""Fast checks without any download. The photos here are made up."""

import hashlib
import io
import zipfile
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from src import data
from src.data import (
    NEAR,
    Photo,
    batches,
    cut_boxes,
    make_split,
    near_copies,
    phash,
    read,
    read_split,
    read_xml,
)
from src.labels import CODES, COUNTRIES, POTHOLE
from src.metrics import Boxes

XML = """<annotation><size><width>200</width><height>100</height></size>
<object><name>D40</name><bndbox><xmin>20</xmin><ymin>50</ymin><xmax>60</xmax><ymax>110</ymax></bndbox></object>
<object><name>Repair</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>9</xmax><ymax>9</ymax></bndbox></object>
<object><name>D00</name><bndbox><xmin>30</xmin><ymin>5</ymin><xmax>30</xmax><ymax>9</ymax></bndbox></object>
</annotation>"""


def test_a_repaired_patch_is_not_a_pothole():
    boxes, labels, others = read_xml(XML.encode())
    assert boxes == [[0.1, 0.5, 0.3, 1.0]]  # cut at the edge of the photo
    assert labels == [POTHOLE] == [CODES.index("D40")]
    assert others == ["Repair"]  # and the D00 box without any width is gone


def test_a_zip_inside_a_zip_is_read_in_place(tmp_path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("India/train/a.xml", "hello " * 1000)
    with zipfile.ZipFile(tmp_path / "all.zip", "w") as z:
        z.writestr("RDD2022/Japan.zip", b"something else")
        z.writestr("RDD2022/India.zip", inner.getvalue())
    start, size = data.inner_zips(tmp_path / "all.zip")["India"]
    with data.country_zip(tmp_path / "all.zip", start, size) as z:
        assert z.read("India/train/a.xml") == b"hello " * 1000


def made_up(n: int, seed=0) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [
        {
            "name": f"India_{i:06}",
            "labels": [] if i % 2 else [int(rng.choice(4, p=[0.5, 0.04, 0.16, 0.3]))],
            "hash": int(rng.integers(0, 2**63)),
        }
        for i in range(n)
    ]


def test_split_is_fixed_and_shares_rare_damage():
    rows = made_up(2000)
    split = make_split(rows, seed=3)
    assert (split == make_split(rows, seed=3)).all()
    assert (split != make_split(rows, seed=4)).any()
    for label in range(4):
        mine = split[[row["labels"] == [label] for row in rows]]
        assert (mine == "test").mean() == pytest.approx(0.15, abs=0.02)


def test_near_duplicates_never_end_up_on_both_sides():
    rows = made_up(600)
    for a, b in zip(rows[:200], rows[200:400], strict=True):
        b["hash"] = a["hash"] ^ 0b101  # two of 64 bits differ
    split = make_split(rows, seed=0)
    hashes = np.array([row["hash"] for row in rows], np.uint64)
    assert (split == "duplicate").sum() > 20
    assert not near_copies(hashes[split == "train"], hashes[split == "test"]).any()
    assert not near_copies(hashes[split == "train"], hashes[split == "val"]).any()
    assert not near_copies(hashes[split == "val"], hashes[split == "test"]).any()
    assert (split == "test").sum() == pytest.approx(90, abs=3)  # the test photos all stay


def picture(seed: int) -> Image.Image:
    coarse = np.random.default_rng(seed).integers(0, 256, (6, 8, 3), np.uint8)
    return Image.fromarray(coarse).resize((320, 240), Image.BICUBIC)


def test_perceptual_hash():
    a, b = picture(0), picture(1)
    smaller = a.resize((200, 150)).point(lambda v: v * 0.9 + 5)
    assert (phash(a) ^ phash(smaller)).bit_count() <= NEAR < (phash(a) ^ phash(b)).bit_count()


def test_boxes_move_with_the_window():
    boxes = Boxes(np.array([[0.1, 0.1, 0.3, 0.3], [0.6, 0.6, 0.8, 0.8]]), np.array([0, 3]))
    seen = cut_boxes(boxes, np.array([0.5, 0.5, 1.0, 1.0]))
    np.testing.assert_allclose(seen.xyxy, [[0.2, 0.2, 0.6, 0.6]], atol=1e-6)
    assert seen.label.tolist() == [3]


def test_random_changes_keep_the_box_on_the_damage(tmp_path, monkeypatch):
    """A red square on grey: wherever the photo is moved or mirrored, the box must follow."""
    monkeypatch.setattr(data, "PHOTOS", tmp_path)
    pixels = np.full((300, 400, 3), 120, np.uint8)
    pixels[90:150, 80:160] = (250, 0, 0)
    Image.fromarray(pixels).save(tmp_path / "India_1.jpg", quality=95)
    photo = Photo("India_1", Boxes(np.array([[0.2, 0.3, 0.4, 0.5]], np.float32), np.array([3])))
    followed = 0
    for seed in range(30):
        image, boxes = read(photo, 160, np.random.default_rng(seed))
        red = (image[..., 0] > 120) & (image[..., 1] < 60)
        if not len(boxes):
            continue
        ys, xs = np.nonzero(red)
        seen = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]) / 160
        np.testing.assert_allclose(boxes.xyxy[0], seen, atol=0.025)
        followed += 1
    assert followed > 15
    plain, boxes = read(photo, 160)
    assert plain.shape == (160, 160, 3) and boxes is photo.boxes

    sizes = [len(b) for _, b in batches([photo] * 11, 32, 2)]
    assert sizes == [2, 2, 2, 2, 2, 1]
    again = [list(batches([photo] * 5, 32, 2, np.random.default_rng(1))) for _ in range(2)]
    assert all((a[0] == b[0]).all() for a, b in zip(*again, strict=True))  # the seed fixes it


def test_committed_split():
    count = Counter()
    for name, part in read_split().items():
        count[name.rsplit("_", 1)[0], part] += 1
    assert sum(count.values()) == 38385
    assert {country for country, _ in count} == set(COUNTRIES)
    assert (count["India", "train"], count["India", "test"]) == (5639, 1155)
    assert sum(n for (_, part), n in count.items() if part == "duplicate") == 1533
    assert {part for _, part in count} == {"train", "val", "test", "duplicate"}


def test_download_goes_on_where_it_stopped_and_checks_the_file(tmp_path, monkeypatch):
    content = np.random.default_rng(0).bytes(5000)
    asked = []

    class Answer(io.BytesIO):
        status = 206

    def urlopen(request):
        start = int(request.get_header("Range")[6:-1])
        asked.append(start)
        return Answer(content[start:])

    monkeypatch.setattr(data.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(data, "ZIP", tmp_path / "all.zip")
    monkeypatch.setattr(data, "MD5", hashlib.md5(content).hexdigest())
    (tmp_path / "all.part").write_bytes(content[:2000])
    data.download()
    assert asked == [2000] and (tmp_path / "all.zip").read_bytes() == content
    data.download()
    assert len(asked) == 1  # nothing to do

    (tmp_path / "all.zip").unlink()
    monkeypatch.setattr(data, "MD5", "something else")
    with pytest.raises(OSError, match="damaged"):
        data.download()
    assert not (tmp_path / "all.zip").exists()
