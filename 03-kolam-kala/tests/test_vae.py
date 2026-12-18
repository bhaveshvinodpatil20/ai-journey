"""The VAE: shapes, the two parts of the loss, and that it can learn. Runs on a CPU in seconds."""

import pytest
import torch

from src.kolam_gen import GeneratorSettings, generate
from src.vae import VAE, fit_vae, reparameterise, sample_vae, vae_loss
from src.weights import load_model, save_model, slerp


def test_shapes():
    net = VAE(latent=8, width=4)
    scores, mu, log_var = net(torch.rand(3, 1, 64, 64))
    assert scores.shape == (3, 1, 64, 64) and mu.shape == log_var.shape == (3, 8)
    assert sample_vae(net.eval(), torch.randn(5, 8)).shape == (5, 64, 64)


def test_kl_is_zero_only_for_the_standard_cloud():
    x = torch.rand(2, 1, 64, 64)
    zero = torch.zeros(2, 8)
    assert vae_loss(x, x, zero, zero)[1].item() == pytest.approx(0)
    assert vae_loss(x, x, zero + 1, zero)[1].item() == pytest.approx(4)  # 8 numbers, 1/2 each
    assert vae_loss(x, x, zero, zero - 2)[1].item() > 0


def test_reparameterised_points_have_the_right_cloud_and_a_gradient():
    torch.manual_seed(0)
    mu = torch.full((20_000, 1), 2.0, requires_grad=True)
    log_var = torch.full((20_000, 1), 0.25).log().requires_grad_()
    z = reparameterise(mu, log_var)
    assert z.mean().item() == pytest.approx(2, abs=0.02)
    assert z.std().item() == pytest.approx(0.5, abs=0.02)
    z.sum().backward()
    assert mu.grad.eq(1).all() and log_var.grad.abs().sum() > 0


def test_learns_and_survives_saving(tmp_path):
    images = generate(GeneratorSettings(count=96)).images
    x = torch.from_numpy(images).float()[:, None] / 255
    net = VAE(latent=8, width=4)
    history = fit_vae(net, x[:64], x[64:], epochs=6, batch_size=16, lr=5e-3, warm_up=3)
    assert history["val_rec"][-1] < history["val_rec"][0]

    save_model(net, tmp_path / "model.safetensors", latent=8, width=4)
    again = load_model(VAE, tmp_path / "model.safetensors")
    z = torch.randn(2, 8)
    torch.testing.assert_close(again.decode(z), net.eval().decode(z))


def test_slerp_starts_and_ends_right_and_keeps_its_distance():
    torch.manual_seed(0)
    a, b = torch.randn(2, 1000)
    torch.testing.assert_close(slerp(a, b, 0), a)
    torch.testing.assert_close(slerp(a, b, 1), b)
    assert slerp(a, b, 0.5).norm() == pytest.approx(a.norm().item(), rel=0.05)
