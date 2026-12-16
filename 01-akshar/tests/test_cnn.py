"""Fast checks on the CNN: shapes, augmentation, saving. No weights needed."""

import torch

from src.cnn import CNN, augment


def test_scores_for_46_classes_and_small_enough():
    model = CNN().eval()
    assert model(torch.zeros(2, 1, 32, 32)).shape == (2, 46)
    assert model.n_params * 4 < 5e6  # the 5 MB limit, in float32


def test_augmentation_moves_the_picture_but_never_flips_it():
    torch.manual_seed(0)
    x = torch.zeros(64, 1, 32, 32)
    x[:, :, 6:26, 8:11] = 1  # a stroke on the left side only
    out = augment(x)
    assert out.shape == x.shape
    assert not torch.equal(out[0], out[1])  # every image gets its own change
    left, right = out[..., :16].sum((1, 2, 3)), out[..., 16:].sum((1, 2, 3))
    assert (left > right).all()


def test_no_change_when_every_limit_is_zero():
    x = torch.rand(3, 1, 32, 32)
    torch.testing.assert_close(augment(x, 0, 0, 0), x, atol=1e-4, rtol=0)


def test_save_and_load_give_the_same_answers(tmp_path):
    model = CNN().eval()
    x = torch.rand(2, 1, 32, 32)
    model.save(tmp_path / "m.safetensors", labels=["a"] * 46)
    torch.testing.assert_close(CNN.load(tmp_path / "m.safetensors")(x), model(x))
