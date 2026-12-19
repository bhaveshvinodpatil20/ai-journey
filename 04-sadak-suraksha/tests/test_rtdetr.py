"""Fast checks of the challenger with random weights. Nothing is downloaded."""

import numpy as np
import torch
from PIL import Image

from src import data
from src.data import Photo
from src.metrics import Boxes
from src.rtdetr import (
    SIDE,
    CocoRoads,
    build,
    build_processor,
    collate,
    load_model,
    predict,
    save,
    to_coco,
)

BOX = np.array([[0.25, 0.5, 0.5, 0.75]], np.float32)


def photos(folder) -> list[Photo]:
    rng = np.random.default_rng(0)
    for i in range(2):
        pixels = rng.integers(0, 256, (90, 120, 3), np.uint8)
        Image.fromarray(pixels).save(folder / f"India_{i}.jpg")
    return [
        Photo("India_0", Boxes(BOX, np.array([3]))),
        Photo("India_1", Boxes(np.zeros((0, 4), np.float32), np.zeros(0, int))),  # a clean road
    ]


def test_coco_format():
    note = to_coco(Boxes(BOX, np.array([3])), image_id=7, side=100)["annotations"][0]
    assert note["bbox"] == [25, 50, 25, 25] and note["area"] == 625 and note["category_id"] == 3


def test_from_photo_to_loss_and_boxes(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "PHOTOS", tmp_path)
    roads = photos(tmp_path)
    batch = collate(CocoRoads(roads, build_processor()).__getitems__([0, 1]))
    assert batch["pixel_values"].shape == (2, 3, SIDE, SIDE)
    assert 0 <= batch["pixel_values"].min() and batch["pixel_values"].max() <= 1
    np.testing.assert_allclose(batch["labels"][0]["boxes"], [[0.375, 0.625, 0.25, 0.25]])
    assert batch["labels"][0]["class_labels"].tolist() == [3]
    assert len(batch["labels"][1]["class_labels"]) == 0

    torch.manual_seed(0)
    model = build()
    loss = model(**batch).loss
    assert torch.isfinite(loss)
    for boxes in predict(model, roads):
        assert len(boxes) <= 300
        assert boxes.xyxy.min(initial=0) > -0.5 and boxes.xyxy.max(initial=1) < 1.5


def test_training_photos_change_every_time(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "PHOTOS", tmp_path)
    roads = CocoRoads(photos(tmp_path), build_processor(), seed=0)
    assert not torch.equal(roads[0]["pixel_values"], roads[0]["pixel_values"])


def test_saved_and_loaded_model_gives_the_same_answer(tmp_path):
    torch.manual_seed(0)
    model = build().eval()
    save(model, tmp_path)
    x = torch.rand(1, 3, SIDE, SIDE)
    with torch.inference_mode():
        before, after = model(pixel_values=x), load_model(tmp_path)(pixel_values=x)
    torch.testing.assert_close(before.logits, after.logits)
    torch.testing.assert_close(before.pred_boxes, after.pred_boxes)
    assert (tmp_path / "preprocessor_config.json").exists()
