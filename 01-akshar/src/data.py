"""Download the UCI Devanagari set and load the fixed split.

Source:  https://archive.ics.uci.edu/dataset/389/devanagari+handwritten+character+dataset
Authors: Shailesh Acharya and Prashnna Gyawali, 2015, doi:10.24432/C5XS53
Licence: CC BY 4.0

Run `python -m src.data` from the project folder to download the images. Add `--make-split` to
rebuild `data/splits.csv.gz`, which is committed so that both models always see the same split.
"""

import csv
import gzip
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.labels import FOLDERS
from src.preprocess import preprocess

URL = "https://archive.ics.uci.edu/static/public/389/devanagari+handwritten+character+dataset.zip"
SHA256 = "752e6a2e6b0d1b475375e6a9db937918bbbf7c6b7d137dbe234264029fd3b88d"
ROOT = "DevanagariHandwrittenCharacterDataset/"
DATA = Path(__file__).resolve().parents[1] / "data"
ZIP, CACHE, SPLITS = (
    DATA / "raw/devanagari.zip",
    DATA / "raw/devanagari.npz",
    DATA / "splits.csv.gz",
)
SEED = 42
VAL_PER_CLASS = 200


def download() -> Path:
    """Fetch the zip once and check that it is the file we trained on."""
    if not ZIP.exists():
        ZIP.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, ZIP)
    digest = hashlib.sha256(ZIP.read_bytes()).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"{ZIP} has an unexpected checksum: {digest}")
    return ZIP


def load_all() -> dict[str, np.ndarray]:
    """All 92,000 images as uint8, shape (n, 32, 32): "original", and "ready" for a model.

    "ready" went through the same `preprocess` as a drawing in the app, so training and serving
    cannot drift apart.
    """
    if not CACHE.exists():
        with zipfile.ZipFile(download()) as z:
            paths = sorted(n for n in z.namelist() if n.endswith(".png"))
            original = [Image.open(io.BytesIO(z.read(p))).convert("L") for p in paths]
        np.savez_compressed(
            CACHE,
            paths=np.array([p.removeprefix(ROOT) for p in paths]),
            original=np.stack([np.asarray(image) for image in original]),
            ready=np.stack([np.uint8(np.rint(preprocess(image) * 255)) for image in original]),
        )
    with np.load(CACHE) as f:
        return dict(f)


def labels_of(paths) -> np.ndarray:
    """Class number of each path such as `Train/character_1_ka/1340.png`."""
    index = {folder: i for i, folder in enumerate(FOLDERS)}
    return np.array([index[p.split("/")[1]] for p in paths])


def make_split(paths: np.ndarray, images: np.ndarray) -> np.ndarray:
    """Keep the authors' test set, and draw validation from their training set, class by class.

    A training image that is byte for byte the same as a validation or test image is left out
    ("duplicate"), so nothing we train on is also used to grade us.
    """
    rng = np.random.default_rng(SEED)
    y = labels_of(paths)
    split = np.where(np.char.startswith(paths, "Test/"), "test", "train").astype("<U9")
    for c in range(len(FOLDERS)):
        pool = np.flatnonzero((y == c) & (split == "train"))
        split[rng.choice(pool, VAL_PER_CLASS, replace=False)] = "val"
    digest = np.array([hashlib.md5(image.tobytes()).hexdigest() for image in images])
    for hold in ("test", "val"):
        seen = set(digest[split == hold])
        earlier = ("train", "val") if hold == "test" else ("train",)
        copy = np.array([d in seen for d in digest]) & np.isin(split, earlier)
        split[copy] = "duplicate"
    return split


def write_split(paths: np.ndarray, split: np.ndarray) -> None:
    rows = "path,split\n" + "".join(f"{p},{s}\n" for p, s in zip(paths, split, strict=True))
    SPLITS.write_bytes(gzip.compress(rows.encode(), mtime=0))  # mtime=0: same bytes every time


def load_split(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Model-ready images (uint8, n x 32 x 32) and class numbers of "train", "val" or "test"."""
    everything = load_all()
    paths, images = everything["paths"], everything["ready"]
    with gzip.open(SPLITS, "rt", encoding="utf-8", newline="") as f:
        split = {row["path"]: row["split"] for row in csv.DictReader(f)}
    keep = np.array([split[p] == name for p in paths])
    return images[keep], labels_of(paths[keep])


if __name__ == "__main__":
    data = load_all()
    if "--make-split" in sys.argv:
        write_split(data["paths"], make_split(data["paths"], data["original"]))
    for part in ("train", "val", "test", "duplicate"):
        _, part_y = load_split(part)
        counts = np.bincount(part_y, minlength=len(FOLDERS))
        print(f"{part:9} {len(part_y):6} images, {counts.min()}-{counts.max()} per class")
