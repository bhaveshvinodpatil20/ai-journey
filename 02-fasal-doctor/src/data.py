"""Download the two datasets, make the split and load images.

Training and lab test: PlantVillage, https://huggingface.co/datasets/mohanty/PlantVillage
    Mohanty, Hughes and Salathé, 2016, doi:10.3389/fpls.2016.01419. Licence: CC BY-SA 3.0.
Field test only: PlantDoc, https://github.com/pratikkayal/PlantDoc-Dataset
    Singh et al., 2020, doi:10.1145/3371158.3371196. Licence: CC BY 4.0. The photos come from the
    internet, so they stay in `data/raw/`: never commit them, and never show them in a notebook.

Run `python -m src.data` from the project folder to download and prepare both. Add `--make-split`
to rebuild `data/splits.csv.gz`, which is committed so that every model sees the same split.
"""

import csv
import gzip
import io
import json
import re
import shutil
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from src.labels import LABELS
from src.preprocess import to_square

DATA = Path(__file__).resolve().parents[1] / "data"
RAW, SPLITS = DATA / "raw", DATA / "splits.csv.gz"
LAB_REPO, LAB_COMMIT = "mohanty/PlantVillage", "9e97599868962bd0079b8db4b7f1efa9185fa1e7"
FIELD_COMMIT = "5467f6012d78d1c446145d5f582da6096f852ae8"
FIELD_URL = f"https://codeload.github.com/pratikkayal/PlantDoc-Dataset/zip/{FIELD_COMMIT}"

SIDE = 256  # images are stored at this size; each model crops or shrinks them further
SEED = 42
VAL_SHARE = TEST_SHARE = 0.15
BLOCK = 40  # photos without a leaf number: this many camera numbers in a row stay together
GUARD = 5  # ... and training photos this close to a held-out one are left out
NEAR = 6  # perceptual hashes that differ in at most this many of 64 bits are near-duplicates


# --- Download -------------------------------------------------------------------------------


def lab_file(name: str) -> Path:
    from huggingface_hub import hf_hub_download

    folder = RAW / "plantvillage"
    return Path(
        hf_hub_download(
            LAB_REPO, name, repo_type="dataset", revision=LAB_COMMIT, local_dir=str(folder)
        )
    )


def field_zip() -> Path:
    path = RAW / "plantdoc.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        with urllib.request.urlopen(FIELD_URL) as response, part.open("wb") as f:
            shutil.copyfileobj(response, f)
        part.rename(path)
    return path


def prepare(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Paths and images (uint8, n x 256 x 256 x 3) of "lab" or "field", cached in `data/raw/`.

    The images stay on disk and are read when needed, because all of them take 5 GB.
    """
    paths_file, images_file = RAW / f"{name}_paths.npy", RAW / f"{name}_{SIDE}.npy"
    if not paths_file.exists():
        folders = {getattr(label, name) for label in LABELS} - {None}
        with zipfile.ZipFile(lab_file("data.zip") if name == "lab" else field_zip()) as z:
            wanted = [
                member
                for member in sorted(z.namelist())
                if member.split("/")[-2] in folders
                and member.lower().endswith((".jpg", ".jpeg", ".png"))
                and (name == "field" or "/color/" in member)
            ]
            images = np.lib.format.open_memmap(
                images_file, mode="w+", dtype=np.uint8, shape=(len(wanted), SIDE, SIDE, 3)
            )
            for i, member in enumerate(wanted):
                images[i] = to_square(Image.open(io.BytesIO(z.read(member))), SIDE)
            images.flush()
        np.save(paths_file, np.array(["/".join(member.split("/")[-2:]) for member in wanted]))
    return np.load(paths_file), np.load(images_file, mmap_mode="r")


def labels_of(paths, name: str) -> np.ndarray:
    """Class number of each path such as `Tomato___healthy/photo.jpg`."""
    index = {getattr(label, name): i for i, label in enumerate(LABELS)}
    return np.array([index[p.split("/")[0]] for p in paths])


# --- Which photos show the same leaf? -------------------------------------------------------


def photo_name(path: str) -> str:
    """`Tomato___healthy/0a1b___RS_HL 0123.JPG` -> `rs_hl 0123`, as in the authors' leaf map."""
    name = path.split("/")[-1].split("___")[-1].split("copy")[0]
    return re.sub(r"\.(jpe?g|png)", "", name, flags=re.IGNORECASE).strip().lower()


def leaf_of(path: str, leaf_map: dict[str, list[str]]) -> tuple[str, tuple[str, int] | None]:
    """A name for the leaf in the photo, plus (series, camera number) if we had to guess the leaf.

    The authors' map has no entry for about 40% of our photos, among them all corn. They took about
    four photos of a leaf in a row (in the map, 99.5% of leaves span fewer than 20 camera numbers),
    so for the rest we keep whole blocks of neighbouring numbers together.
    """
    folder, name = path.split("/")[0], photo_name(path)
    known = [leaf for leaf in leaf_map.get(name, []) if leaf.split(":::")[0] == folder]
    if known:
        return known[0], None
    match = re.match(r"(.*?)\s*(\d+)(\.\d+)?(\s*day.*)?$", name)
    if not match:
        return f"{folder}:{name}", None
    series, number = match[1], int(match[2])
    if "leaf" in series and number < 1000:  # "Leaf 349.1" is leaf 349, shot 1
        return f"{folder}:{series}:{number}", None
    return f"{folder}:{series}:{number // BLOCK * BLOCK}", (f"{folder}:{series}", number)


# --- Perceptual hash ------------------------------------------------------------------------


def phash(image: np.ndarray) -> np.uint64:
    """64 bits that barely change when a photo is resized, compressed or made brighter.

    Shrink to 32 x 32 grey, keep the 8 x 8 lowest frequencies, and note which are above the median.
    """
    from scipy.fft import dctn

    grey = np.asarray(Image.fromarray(image).convert("L").resize((32, 32), Image.LANCZOS), float)
    low = dctn(grey, norm="ortho")[:8, :8].ravel()
    bits = low > np.median(low[1:])  # the first value is only the average brightness
    return np.packbits(bits).view(">u8")[0].astype(np.uint64)


def near_copies(hashes: np.ndarray, against: np.ndarray) -> np.ndarray:
    """For each hash: is there one in `against` that differs in at most NEAR bits?"""
    if not len(against):
        return np.zeros(len(hashes), bool)
    parts = np.array_split(hashes, max(1, len(hashes) // 500))
    return np.concatenate(
        [(np.bitwise_count(part[:, None] ^ against[None]).min(1) <= NEAR) for part in parts]
    )


# --- Split ----------------------------------------------------------------------------------


def make_split(paths: np.ndarray, hashes: np.ndarray, leaf_map: dict) -> np.ndarray:
    """Class by class, put whole leaves in train, val (15%) or test (15%).

    Then leave out training and validation photos that still resemble a held-out one:
    "neighbour" (taken right before or after it, leaf unknown) and "duplicate" (perceptual hash).
    The test split always keeps its photos.
    """
    rng = np.random.default_rng(SEED)
    y = labels_of(paths, "lab")
    leaves, cameras = zip(*(leaf_of(p, leaf_map) for p in paths), strict=True)
    leaves = np.array(leaves)
    split = np.full(len(paths), "train", dtype="<U9")
    for c in range(len(LABELS)):
        mine = np.flatnonzero(y == c)
        names = np.unique(leaves[mine])
        rng.shuffle(names)
        sizes = Counter(leaves[mine].tolist())
        for hold, share in (("test", TEST_SHARE), ("val", VAL_SHARE)):
            count = 0
            while count < share * len(mine):
                leaf, names = names[0], names[1:]
                split[mine[leaves[mine] == leaf]] = hold
                count += sizes[leaf.item()]

    for hold, earlier in (("test", ("train", "val")), ("val", ("train",))):
        taken = {
            (cameras[i][0], cameras[i][1] + step)
            for i in np.flatnonzero(split == hold)
            if cameras[i]
            for step in range(-GUARD, GUARD + 1)
        }
        for i in np.flatnonzero(np.isin(split, earlier)):
            if cameras[i] in taken:
                split[i] = "neighbour"
        rest = np.flatnonzero(np.isin(split, earlier))
        split[rest[near_copies(hashes[rest], hashes[split == hold])]] = "duplicate"
    return split


def write_split(paths: np.ndarray, split: np.ndarray) -> None:
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(
        [("path", "split"), *zip(paths, split, strict=True)]
    )
    SPLITS.write_bytes(gzip.compress(out.getvalue().encode(), mtime=0))  # same bytes every time


def read_split() -> dict[str, str]:
    with gzip.open(SPLITS, "rt", encoding="utf-8", newline="") as f:
        return {row["path"]: row["split"] for row in csv.DictReader(f)}


class Photos:
    """Images that stay on disk. `photos[[3, 1, 2]]` reads those three, as uint8."""

    def __init__(self, images: np.ndarray, rows: np.ndarray, y: np.ndarray, paths: np.ndarray):
        self.images, self.rows, self.y, self.paths = images, rows, y, paths

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i) -> np.ndarray:
        return self.images[self.rows[i]]


def clean_field(y: np.ndarray, hashes: np.ndarray) -> np.ndarray:
    """Which field photos to score. Some are in PlantDoc twice, and often with another disease.

    Keep one of each, or none if the labels disagree: then nobody knows the right answer. These
    photos differ so much from each other that the hash finds copies reliably.
    """
    same = np.bitwise_count(hashes[:, None] ^ hashes[None]) <= NEAR
    first = same.argmax(1) == np.arange(len(y))
    agree = np.array([len(np.unique(y[row])) == 1 for row in same])
    return np.flatnonzero(first & agree)


def load(name: str) -> Photos:
    """ "train", "val" or "test" from PlantVillage, or "field" for our classes in PlantDoc."""
    if name == "field":
        paths, images = prepare("field")
        y = labels_of(paths, "field")
        rows = clean_field(y, all_hashes(images, "field"))
        return Photos(images, rows, y[rows], paths[rows])
    paths, images = prepare("lab")
    split = read_split()
    rows = np.flatnonzero([split[p] == name for p in paths])
    return Photos(images, rows, labels_of(paths[rows], "lab"), paths[rows])


def leaf_masks(photos: Photos) -> tuple[np.ndarray, np.ndarray]:
    """Which pixels belong to the leaf, from the cut-out copies that PlantVillage also has.

    Returns the rows that have a usable cut-out, and one mask (256 x 256, True = leaf) for each.
    Left out: cut-outs that failed, and leaves that fill the whole photo.
    """
    rows, masks = [], []
    with zipfile.ZipFile(lab_file("data.zip")) as z:
        # The copies have the same camera name, but not always the same file name.
        members = {
            (member.split("/")[-2], photo_name(member.replace("_final_masked", ""))): member
            for member in z.namelist()
            if "/segmented/" in member and not member.endswith("/")
        }
        for i, path in enumerate(photos.paths):
            member = members.get((path.split("/")[0], photo_name(path)))
            if member:
                cut_out = to_square(Image.open(io.BytesIO(z.read(member))), SIDE)
                mask = cut_out.max(2) > 24  # the background is black, with a little JPEG noise
                if 0.05 < mask.mean() < 0.95:
                    rows.append(i)
                    masks.append(mask)
    return np.array(rows), np.array(masks)


def all_hashes(images: np.ndarray, name: str) -> np.ndarray:
    cache = RAW / f"{name}_phash.npy"
    if not cache.exists():
        np.save(cache, np.array([phash(image) for image in images]))
    return np.load(cache)


if __name__ == "__main__":
    lab_paths, lab_images = prepare("lab")
    if "--make-split" in sys.argv:
        leaf_map = json.loads(lab_file("leaf_grouping/leaf-map.json").read_text("utf-8"))
        write_split(lab_paths, make_split(lab_paths, all_hashes(lab_images, "lab"), leaf_map))
    for part in ("train", "val", "test", "neighbour", "duplicate", "field"):
        counts = np.bincount(load(part).y, minlength=len(LABELS))
        print(f"{part:9} {counts.sum():6} photos, largest class {counts.max()}")
