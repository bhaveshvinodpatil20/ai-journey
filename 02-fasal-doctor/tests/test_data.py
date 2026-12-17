"""Fast checks on the split. They need no images: only the committed index file."""

from collections import Counter

import numpy as np

from src.data import clean_field, labels_of, leaf_of, make_split, near_copies, phash, read_split
from src.labels import CROPS, KEYS, LABELS, SHARED

RUST = "Corn_(maize)___Common_rust_"


def test_labels():
    assert len(set(KEYS)) == len(LABELS) == 19
    assert CROPS == ["Corn", "Bell pepper", "Potato", "Tomato"]
    assert len(SHARED) == 15
    assert LABELS[KEYS.index("tomato_early_blight")].hi == "टमाटर: अगेती झुलसा"


def test_committed_split():
    split = read_split()
    count = Counter(split.values())
    assert sum(count.values()) == 26639
    assert (count["train"], count["val"], count["test"]) == (17576, 4104, 4235)
    for part in ("train", "val", "test"):
        paths = [p for p, s in split.items() if s == part]
        assert np.bincount(labels_of(paths, "lab"), minlength=19).min() >= 20


def test_leaf_from_the_map_or_from_the_camera_number():
    leaf_map = {"rs_hl 12": ["Tomato___healthy:::7.0", "Peach___healthy:::7.0"]}
    assert leaf_of("Tomato___healthy/ab___RS_HL 12.JPG", leaf_map) == (
        "Tomato___healthy:::7.0",
        None,
    )
    first, camera = leaf_of(f"{RUST}/ab___RS_Rust 2234.JPG", {})
    assert camera == (f"{RUST}:rs_rust", 2234)
    assert leaf_of(f"{RUST}/cd___RS_Rust 2236.JPG", {})[0] == first
    assert leaf_of(f"{RUST}/cd___RS_Rust 2436.JPG", {})[0] != first
    shots = {leaf_of(f"Tomato___healthy/x___GH_HL Leaf 349{s}.JPG", {}) for s in ("", ".1", ".2")}
    assert len(shots) == 1


def test_split_never_shares_a_leaf():
    paths = np.array(
        [f"{label.lab}/x___SERIES {n}.JPG" for label in LABELS for n in range(1000, 2000, 2)]
    )
    hashes = np.random.default_rng(0).integers(0, 2**64, len(paths), dtype=np.uint64)
    split = make_split(paths, hashes, {})
    assert (split == make_split(paths, hashes, {})).all()  # the seed fixes it
    leaves = np.array([leaf_of(p, {})[0] for p in paths])
    number = np.array([int(p.split()[-1][:-4]) for p in paths])
    for hold, earlier in (("test", ["train", "val"]), ("val", ["train"])):
        other = np.isin(split, earlier)
        assert not set(leaves[split == hold]) & set(leaves[other])
        for label in LABELS:
            mine = np.char.startswith(paths, label.lab + "/")
            gap = np.abs(number[mine & (split == hold)][:, None] - number[mine & other][None])
            assert gap.min() > 5


def test_perceptual_hash_finds_copies():
    rng = np.random.default_rng(0)
    photo = np.kron(rng.integers(40, 200, (8, 8, 3)), np.ones((32, 32, 1))).astype(np.uint8)
    other = np.kron(rng.integers(40, 200, (8, 8, 3)), np.ones((32, 32, 1))).astype(np.uint8)
    noisy = np.uint8(np.clip(photo * 1.1 + rng.normal(0, 3, photo.shape), 0, 255))
    against = np.array([phash(photo)])
    assert near_copies(np.array([phash(noisy), phash(other)]), against).tolist() == [True, False]


def test_field_photos_with_two_labels_are_dropped():
    a, b, c = np.uint64(0), np.uint64(2**40 - 1), np.uint64(2**64 - 1)
    hashes, y = np.array([a, a, b, b, c]), np.array([1, 1, 2, 3, 4])
    assert clean_field(y, hashes).tolist() == [0, 4]
