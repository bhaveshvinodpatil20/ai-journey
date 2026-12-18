"""The GAN: shapes, and that both players move. Runs on a CPU in seconds."""

import torch

from src.dcgan import Discriminator, Generator, Variety, fit_gan, sample_gan
from src.kolam_gen import GeneratorSettings, generate
from src.weights import load_model, save_model


def test_shapes():
    g, d = Generator(latent=10, width=4), Discriminator(width=4)
    pictures = g(torch.randn(8, 10))
    assert pictures.shape == (8, 1, 64, 64) and pictures.abs().max() <= 1
    assert d(pictures).shape == (8,)
    drawn = sample_gan(g.eval(), torch.randn(5, 10))
    assert drawn.shape == (5, 64, 64) and 0 <= drawn.min() and drawn.max() <= 1


def test_one_short_game(tmp_path):
    torch.manual_seed(0)
    images = generate(GeneratorSettings(count=64)).images
    x = torch.from_numpy(images).float()[:, None] / 255
    g, d = Generator(latent=10, width=4), Discriminator(width=4)
    before = [p.clone() for p in (*g.parameters(), *d.parameters())]
    seen = []
    averaged, history = fit_gan(
        g, d, x, epochs=2, batch_size=16, lr=2e-4, after_epoch=lambda epoch, net: seen.append(epoch)
    )
    after = [*g.parameters(), *d.parameters()]
    assert all(not torch.equal(a, b) for a, b in zip(before, after, strict=True))
    assert seen == [1, 2] and all(len(values) == 2 for values in history.values())

    save_model(averaged, tmp_path / "model.safetensors", latent=10, width=4)
    z = torch.randn(2, 10)
    torch.testing.assert_close(
        load_model(Generator, tmp_path / "model.safetensors")(z), averaged(z)
    )


def test_variety_notices_a_generator_that_repeats_itself():
    different, same = torch.randn(16, 3, 4, 4), torch.randn(1, 3, 4, 4).repeat(16, 1, 1, 1)
    assert Variety()(different)[:, -1].min() > 0.3
    assert Variety()(same)[:, -1].max() < 1e-3


def test_discriminator_compares_opposite_corners():
    """Does a change in one corner change how much the opposite corner matters?"""
    torch.manual_seed(0)
    d = Discriminator(width=4)

    def corner_gradient(far_corner):
        x = torch.zeros(8, 1, 64, 64)
        x[:, :, -6:, -6:] = far_corner
        x.requires_grad_()
        d(x).sum().backward()
        return x.grad[:, :, :6, :6]

    assert not torch.allclose(corner_gradient(-3.0), corner_gradient(3.0), atol=1e-7)
