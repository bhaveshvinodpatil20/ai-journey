"""Download RDD2022, make the split, and load photos with their boxes.

RDD2022: road photos from six countries, with boxes for cracks and potholes.
    Arya, Maeda, Ghosh, Toshniwal and Sekimoto, 2022, https://arxiv.org/abs/2209.08538
    Licence: CC BY-SA 4.0, share-alike. Trained weights and example photos keep that licence.

We take the authors' own file from Figshare (doi:10.6084/m9.figshare.21431547). The handy copy
`dronefreak/RDD2022` on the Hugging Face Hub has the same photos but the wrong potholes: it dropped
all 6,544 of them and calls repaired patches "pothole" instead (checked on 2026-12-19).

Run `python -m src.data` from the project folder to download and prepare everything (13.3 GB). Add
`--make-split` to rebuild `data/splits.csv.gz`, which is committed so that every model sees the
same split.
"""

import csv
import gzip
import hashlib
import io
import json
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from src.labels import CODES, COUNTRIES, NAMES
from src.metrics import Boxes

DATA = Path(__file__).resolve().parents[1] / "data"
RAW, SPLITS = DATA / "raw", DATA / "splits.csv.gz"
ZIP, PHOTOS = RAW / "RDD2022_released_through_CRDDC2022.zip", RAW / "photos"
URL = "https://ndownloader.figshare.com/files/38030910"
MD5 = "b62bd51d2ffcfaa76c60f234f0cc2bb3"  # published by Figshare

LONGEST = 1280  # Norway's photos are 3,650 pixels wide. Smaller ones load ten times faster
WORKERS = 8


# --- Download -------------------------------------------------------------------------------


def download() -> None:
    """Fetch the zip. If the connection drops, the next call goes on where it stopped."""
    if ZIP.exists():
        return
    part = ZIP.with_suffix(".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    have = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(URL, headers={"Range": f"bytes={have}-"})
    with urllib.request.urlopen(request) as response, part.open("ab") as f:
        if response.status != 206:
            f.truncate(0)  # the server sends everything again
        while block := response.read(1 << 20):
            f.write(block)
    digest = hashlib.md5()
    with part.open("rb") as f:
        while block := f.read(1 << 22):
            digest.update(block)
    if digest.hexdigest() != MD5:
        raise OSError(f"{part} is damaged or incomplete: delete it, or run this again")
    part.rename(ZIP)


class Slice(io.RawIOBase):
    """A part of a file that looks like a file of its own.

    The zip holds one zip for each country, not compressed again, so we can open those in place.
    """

    def __init__(self, path: Path, start: int, size: int):
        self.file, self.start, self.size, self.place = path.open("rb"), start, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.place

    def seek(self, offset: int, whence: int = 0) -> int:
        self.place = offset + (0, self.place, self.size)[whence]
        return self.place

    def readinto(self, buffer) -> int:
        self.file.seek(self.start + self.place)
        data = self.file.read(min(len(buffer), self.size - self.place))
        buffer[: len(data)] = data
        self.place += len(data)
        return len(data)

    def close(self) -> None:
        self.file.close()
        super().close()


def country_zip(path: Path, start: int, size: int) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(Slice(path, start, size), 1 << 18))


def inner_zips(path: Path) -> dict[str, tuple[int, int]]:
    """Where each country's zip starts inside the big one, and how long it is."""
    places = {}
    with zipfile.ZipFile(path) as outer, path.open("rb") as raw:
        for info in outer.infolist():
            raw.seek(info.header_offset + 26)  # the lengths of two fields that follow the header
            name_size, extra_size = np.frombuffer(raw.read(4), "<u2")
            start = info.header_offset + 30 + int(name_size) + int(extra_size)
            places[Path(info.filename).stem] = (start, info.file_size)
    return places


# --- Prepare --------------------------------------------------------------------------------


def read_xml(text: bytes) -> tuple[list[list[float]], list[int], list[str]]:
    """Boxes of our four classes as shares of the photo, their class numbers, and all other codes.

    The annotations also have codes that the challenge doesn't score, such as Repair, D43 (a worn
    crosswalk) or D44 (a worn white line). We leave those out.
    """
    root = ET.fromstring(text)
    width, height = (float(root.findtext(f"size/{side}")) for side in ("width", "height"))
    boxes, labels, others = [], [], []
    for item in root.iter("object"):
        code = item.findtext("name").strip()
        if code not in CODES:
            others.append(code)
            continue
        corners = [float(item.findtext(f"bndbox/{c}")) for c in ("xmin", "ymin", "xmax", "ymax")]
        box = np.clip(np.array(corners) / (width, height, width, height), 0, 1)
        if (box[2:] > box[:2]).all():  # a few boxes have no width or no height
            boxes.append([round(x, 5) for x in box.tolist()])
            labels.append(CODES.index(code))
    return boxes, labels, others


def phash(image: Image.Image) -> int:
    """64 bits that barely change when a photo is resized, compressed or made brighter.

    Shrink to 32 x 32 grey, keep the 8 x 8 lowest frequencies, and note which are above the median.
    """
    from scipy.fft import dctn

    grey = np.asarray(image.convert("L").resize((32, 32), Image.LANCZOS), float)
    low = dctn(grey, norm="ortho")[:8, :8].ravel()
    bits = low > np.median(low[1:])  # the first value is only the average brightness
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def prepare(country: str, path: Path = ZIP) -> list[dict]:
    """Unpack the labelled photos of one country, and list them with their boxes and hashes."""
    index = RAW / "index" / f"{country}.json"
    if index.exists():
        return json.loads(index.read_text("utf-8"))
    PHOTOS.mkdir(parents=True, exist_ok=True)
    start, size = inner_zips(path)[country]
    with country_zip(path, start, size) as z:
        files = {Path(name).name: name for name in z.namelist() if "/train/" in name}
    names = sorted(name[:-4] for name in files if name.endswith(".xml"))

    def unpack(mine: list[str]) -> list[dict]:
        rows = []
        with country_zip(path, start, size) as z:
            for name in mine:
                boxes, labels, others = read_xml(z.read(files[f"{name}.xml"]))
                data = z.read(files[f"{name}.jpg"])
                image = Image.open(io.BytesIO(data))
                original = image.size
                if max(original) > LONGEST:
                    scale = LONGEST / max(original)
                    image.draft("RGB", [LONGEST, LONGEST])
                    small = [round(side * scale) for side in original]
                    image = image.convert("RGB").resize(small, Image.BILINEAR)
                    image.save(PHOTOS / f"{name}.jpg", quality=92)
                else:
                    (PHOTOS / f"{name}.jpg").write_bytes(data)
                rows.append(
                    {"name": name, "size": original, "boxes": boxes, "labels": labels}
                    | {"others": others, "hash": phash(image)}
                )
        return rows

    with ThreadPoolExecutor(WORKERS) as pool:
        parts = pool.map(unpack, [names[i::WORKERS] for i in range(WORKERS)])
    rows = sorted((row for part in parts for row in part), key=lambda row: row["name"])
    index.parent.mkdir(exist_ok=True)
    index.write_text(json.dumps(rows), "utf-8")
    return rows


# --- Split ----------------------------------------------------------------------------------

SEED = 42
TEST_SHARE, VAL_SHARE = 0.15, 0.10
NEAR = 6  # perceptual hashes that differ in at most this many of 64 bits are near-duplicates
CLEAN_SHARE = 0.2  # of the training photos: roads without damage, to learn what to leave alone


def near_copies(hashes: np.ndarray, against: np.ndarray) -> np.ndarray:
    """For each hash: is there one in `against` that differs in at most NEAR bits?"""
    if not len(against):
        return np.zeros(len(hashes), bool)
    parts = np.array_split(hashes, max(1, len(hashes) // 500))
    return np.concatenate(
        [(np.bitwise_count(part[:, None] ^ against[None]).min(1) <= NEAR) for part in parts]
    )


def make_split(rows: list[dict], seed: int) -> np.ndarray:
    """Split one country: 15% test, 10% validation, the rest training.

    Photos are grouped by the rarest damage they show, and each group is split by itself. So every
    part gets its share of rare damage, and of clean roads.

    Then a training or validation photo that looks almost the same as a test photo becomes a
    "duplicate", and so does a training photo that looks like a validation photo. The test photos
    all stay. The file numbers are no help: the authors have shuffled them.
    """
    rng = np.random.default_rng([SEED, seed])
    count = Counter(label for row in rows for label in row["labels"])
    rarest = [min(row["labels"], key=count.__getitem__, default=-1) for row in rows]
    split = np.full(len(rows), "train", dtype="<U9")
    for group in sorted(set(rarest)):
        mine = rng.permutation(np.flatnonzero(np.array(rarest) == group))
        test, val = (round(len(mine) * share) for share in (TEST_SHARE, VAL_SHARE))
        split[mine[:test]], split[mine[test : test + val]] = "test", "val"
    hashes = np.array([row["hash"] for row in rows], np.uint64)
    for hold, earlier in (("test", ("train", "val")), ("val", ("train",))):
        rest = np.flatnonzero(np.isin(split, earlier))
        split[rest[near_copies(hashes[rest], hashes[split == hold])]] = "duplicate"
    return split


def write_split(split: dict[str, str]) -> None:
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows([("photo", "split"), *split.items()])
    SPLITS.write_bytes(gzip.compress(out.getvalue().encode(), mtime=0))  # same bytes every time


def read_split() -> dict[str, str]:
    with gzip.open(SPLITS, "rt", encoding="utf-8", newline="") as f:
        return {row["photo"]: row["split"] for row in csv.DictReader(f)}


# --- Photos ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Photo:
    name: str
    boxes: Boxes

    @property
    def country(self) -> str:
        return self.name.rsplit("_", 1)[0]


def load(part: str) -> list[Photo]:
    """One part of the split: "train", "val", "test" or "duplicate", from all countries."""
    split = read_split()
    return [
        Photo(
            row["name"],
            Boxes(np.array(row["boxes"], np.float32).reshape(-1, 4), np.array(row["labels"], int)),
        )
        for country in COUNTRIES
        for row in prepare(country)
        if split[row["name"]] == part
    ]


def training_photos() -> list[Photo]:
    """Every training photo with damage, plus a few clean roads, so that they make up 20%."""
    photos = load("train")
    clean = [photo for photo in photos if not len(photo.boxes)]
    damaged = [photo for photo in photos if len(photo.boxes)]
    wanted = round(len(damaged) * CLEAN_SHARE / (1 - CLEAN_SHARE))
    picked = np.random.default_rng(SEED).permutation(len(clean))[:wanted]
    return damaged + [clean[i] for i in sorted(picked)]


def random_window(rng: np.random.Generator) -> np.ndarray:
    """The whole photo, or a part of it: half to all of its width and height."""
    if rng.random() < 0.4:
        return np.array([0.0, 0.0, 1.0, 1.0])
    size = np.clip(rng.uniform(0.5, 1) * rng.uniform(0.85, 1.15, 2), 0, 1)
    corner = rng.random(2) * (1 - size)
    return np.concatenate([corner, corner + size])


def cut_boxes(boxes: Boxes, window: np.ndarray) -> Boxes:
    """The boxes as seen through a window. A box stays if at least 40% of it is still visible."""
    size = np.tile(window[2:] - window[:2], 2)
    moved = (boxes.xyxy - np.tile(window[:2], 2)) / size
    seen = np.clip(moved, 0, 1)
    area, seen_area = (np.prod(x[:, 2:] - x[:, :2], axis=1) for x in (moved, seen))
    stays = seen_area >= 0.4 * area
    return Boxes(seen[stays].astype(np.float32), boxes.label[stays])


def other_light(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Darker or brighter, more or less contrast, and a slight tint, all in one lookup table."""
    grey = np.arange(256)
    bright, contrast = rng.uniform(0.7, 1.3, 2)
    curve = (grey * bright - 110) * contrast + 110
    table = [(curve * tint).clip(0, 255).round().astype(int) for tint in rng.uniform(0.93, 1.07, 3)]
    return image.point(np.concatenate(table).tolist())


def read(photo: Photo, side: int, rng: np.random.Generator | None = None):
    """The photo as side x side x 3 numbers from 0 to 255, and its boxes.

    With `rng` it is changed at random, for training: a window, a mirror image, other light. Never
    upside down, because a road is always below the sky.
    """
    boxes = photo.boxes
    with Image.open(PHOTOS / f"{photo.name}.jpg") as image:
        image = image.convert("RGB")
    window = random_window(rng) if rng else np.array([0.0, 0.0, 1.0, 1.0])
    place = (window * np.tile(image.size, 2)).tolist()
    image = image.resize((side, side), Image.BILINEAR, box=place)
    if rng:
        boxes = cut_boxes(boxes, window)
        if rng.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            mirrored = boxes.xyxy[:, [2, 1, 0, 3]] * [-1, 1, -1, 1] + [1, 0, 1, 0]
            boxes = Boxes(mirrored.astype(np.float32), boxes.label)
        image = other_light(image, rng)
    return np.asarray(image), boxes


def batches(photos: list[Photo], side: int, size: int, rng: np.random.Generator | None = None):
    """Batches of (n x side x side x 3 numbers, boxes). With `rng`: shuffled and changed at random.

    Threads read ahead, so that the GPU doesn't have to wait.
    """
    order = np.arange(len(photos)) if rng is None else rng.permutation(len(photos))
    seeds = [None] * len(photos) if rng is None else rng.spawn(len(photos))
    starts = range(0, len(order), size)
    with ThreadPoolExecutor(WORKERS) as pool:
        waiting = []
        for start in [*starts, *[None] * 4]:
            if start is not None:
                rows = order[start : start + size]
                waiting.append([pool.submit(read, photos[i], side, seeds[i]) for i in rows])
            if waiting and (len(waiting) > 4 or start is None):
                pixels, boxes = zip(*(job.result() for job in waiting.pop(0)), strict=True)
                yield np.stack(pixels), list(boxes)


if __name__ == "__main__":
    download()
    countries = {country: prepare(country) for country in COUNTRIES}
    if "--make-split" in sys.argv:
        write_split(
            {
                row["name"]: str(part)
                for seed, rows in enumerate(countries.values())
                for row, part in zip(rows, make_split(rows, seed), strict=True)
            }
        )
    split = read_split()
    print("Boxes:".ljust(20), "photos", " clean", *(name.rjust(18) for name in NAMES))
    for country, rows in countries.items():
        count = Counter(label for row in rows for label in row["labels"])
        clean = sum(not row["labels"] for row in rows)
        numbers = (f"{count[c]:18,}" for c in range(len(NAMES)))
        print(f"{COUNTRIES[country]:20} {len(rows):6,} {clean:6,}", *numbers)
    print("\nPhotos:".ljust(21), *(part.rjust(9) for part in ("train", "val", "test", "duplicate")))
    for country, rows in countries.items():
        count = Counter(split[row["name"]] for row in rows)
        numbers = (f"{count[part]:9,}" for part in ("train", "val", "test", "duplicate"))
        print(f"{COUNTRIES[country]:20}", *numbers)
