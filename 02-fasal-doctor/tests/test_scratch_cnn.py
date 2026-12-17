"""Fast checks on the small CNN, the augmentation and the training loop. No weights needed."""

import numpy as np
import pytest
import torch

from src.data import Photos
from src.models import count_weights, load_model, save_model
from src.scratch_cnn import ScratchCNN
from src.training import as_input, augment, batches, class_weights, fit


def photos(n=12, classes=3) -> Photos:
    """Tiny made-up photos: class 0 is red, 1 is green, 2 is blue."""
    y = np.arange(n) % classes
    images = np.zeros((n, 256, 256, 3), np.uint8)
    images[np.arange(n), :, :, y] = 200
    return Photos(images, np.arange(n), y, np.array([f"photo {i}" for i in range(n)]))


def test_scores_for_19_classes():
    model = ScratchCNN().eval()
    assert model(torch.zeros(2, 3, 128, 128)).shape == (2, 19)
    assert count_weights(model) == 1_178_099


def test_batches_cover_every_photo_once():
    some = photos(10)
    seen = [y for _, y in batches(some, 4, np.random.default_rng(0))]
    assert [len(y) for y in seen] == [4, 4, 2]
    assert sorted(np.concatenate(seen)) == sorted(some.y)
    for images, y in batches(some, 4):
        assert (images[np.arange(len(y)), 0, 0, y] == 200).all()  # photos keep their labels


def test_augmentation_without_limits_only_flips():
    torch.manual_seed(0)
    x = torch.rand(32, 3, 16, 16)
    out = augment(x, degrees=0, zoom=0, jitter=0)
    flips = torch.stack([x, x.flip(2), x.flip(3), x.flip(2, 3)])
    gap = (flips - out).abs().amax((2, 3, 4))  # 4 ways x 32 images
    assert (gap.min(0).values < 1e-4).all()
    assert len(gap.argmin(0).unique()) == 4  # all four ways happen


def test_augmentation_keeps_the_range():
    torch.manual_seed(0)
    out = augment(torch.rand(8, 3, 32, 32))
    assert out.shape == (8, 3, 32, 32)
    assert 0 <= out.min() and out.max() <= 1


def test_rare_classes_weigh_more():
    weight = class_weights(np.array([0] * 100 + [1] * 4), 2)
    assert weight[1] / weight[0] == pytest.approx(5)  # the square root of 25


def test_training_learns_colours():
    torch.manual_seed(0)
    model = ScratchCNN(classes=3, dropout=0)
    some = photos()
    history = fit(model, some, some, epochs=6, batch_size=4, lr=3e-3, patience=6)
    assert history["train_loss"][-1] < history["train_loss"][0]
    assert not model.training


def test_save_and_load_give_the_same_answers(tmp_path):
    model = ScratchCNN().eval()
    x = as_input(photos(2)[[0, 1]], 128)
    save_model(model, tmp_path / "m.safetensors")
    torch.testing.assert_close(load_model(tmp_path / "m.safetensors")(x), model(x))
