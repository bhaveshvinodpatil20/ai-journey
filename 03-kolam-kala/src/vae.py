"""The baseline: a convolutional variational autoencoder (AI-For-Beginners, lesson 09).

The encoder squeezes a kolam into 32 numbers, and the decoder draws it again from those numbers.
The encoder does not give one point but a small cloud: a middle `mu` and a width. We pick a random
point in the cloud, so the decoder learns that nearby points mean similar kolams. Later we throw the
encoder away, pick random points ourselves, and the decoder draws new kolams.
"""

import math
import time

import torch
import torch.nn.functional as F
from torch import nn


class VAE(nn.Module):
    def __init__(self, latent: int = 32, width: int = 32):
        super().__init__()
        self.latent, self.width = latent, width
        w = width

        def down(a, b):  # halves the picture
            return [nn.Conv2d(a, b, 4, 2, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU()]

        def up(a, b):  # doubles the picture
            return [nn.ConvTranspose2d(a, b, 4, 2, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU()]

        self.encoder = nn.Sequential(  # 64 -> 32 -> 16 -> 8 -> 4 pixels
            *down(1, w), *down(w, 2 * w), *down(2 * w, 4 * w), *down(4 * w, 8 * w), nn.Flatten()
        )
        self.to_cloud = nn.Linear(8 * w * 16, 2 * latent)
        self.from_latent = nn.Linear(latent, 8 * w * 16)
        self.decoder = nn.Sequential(  # 4 -> 8 -> 16 -> 32 -> 64 pixels
            nn.Unflatten(1, (8 * w, 4, 4)),
            *up(8 * w, 4 * w),
            *up(4 * w, 2 * w),
            *up(2 * w, w),
            nn.ConvTranspose2d(w, 1, 4, 2, 1),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The middle of the cloud, and the logarithm of its squared width."""
        mu, log_var = self.to_cloud(self.encoder(x)).chunk(2, dim=1)
        return mu, log_var

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Scores for every pixel. A sigmoid turns them into 0 to 1."""
        return self.decoder(self.from_latent(z))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_var = self.encode(x)
        return self.decode(reparameterise(mu, log_var)), mu, log_var


def reparameterise(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """A random point in the cloud, written so that mu and the width can still learn.

    Picking a random point has no gradient. So we pick the randomness first, from a fixed cloud
    around zero, and then stretch and move it. Stretching and moving are ordinary maths.
    """
    return mu + torch.exp(0.5 * log_var) * torch.randn_like(mu)


def vae_loss(scores, x, mu, log_var) -> tuple[torch.Tensor, torch.Tensor]:
    """The two parts of the loss, both per picture.

    Reconstruction: is every pixel the same as in the original? KL: how far is the cloud from the
    standard one, with its middle at zero and width 1? Without it the clouds would drift apart, and
    a random point would land between them, where the decoder knows nothing.
    """
    reconstruction = F.binary_cross_entropy_with_logits(scores, x, reduction="sum") / len(x)
    mu, log_var = mu.float(), log_var.float()
    kl = 0.5 * (mu**2 + log_var.exp() - 1 - log_var).sum() / len(x)
    return reconstruction, kl


def fit_vae(
    net: VAE, train: torch.Tensor, val: torch.Tensor, *, epochs, batch_size, lr, warm_up, seed=42
) -> dict:
    """Train in fp16 on a GPU. Pictures are n x 1 x 64 x 64, from 0 to 1, on the same device.

    The KL part grows from 0 to its full weight over `warm_up` epochs. Otherwise the easiest way to
    a small loss is to make every cloud the standard one, and then z says nothing about the kolam.
    """
    device = train.device.type
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = len(train) // batch_size
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=epochs * steps)
    # Our loss adds up 4,096 pixels, so it is large. The usual 65,536 would be too much for fp16.
    scaler = torch.amp.GradScaler(device, init_scale=64, enabled=device == "cuda")
    history = {name: [] for name in ("train_rec", "train_kl", "val_rec", "val_kl")}
    began = time.perf_counter()
    for epoch in range(1, epochs + 1):
        net.train()
        weight = min(1.0, epoch / warm_up)
        total = torch.zeros(2, device=device)
        for rows in torch.randperm(len(train), device=device)[: steps * batch_size].split(
            batch_size
        ):
            x = train[rows]
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                scores, mu, log_var = net(x)
            reconstruction, kl = vae_loss(scores.float(), x, mu, log_var)
            scaler.scale(reconstruction + weight * kl).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(net.parameters(), 1000)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            schedule.step()
            total += torch.stack([reconstruction.detach(), kl.detach()])
        with torch.inference_mode():
            net.eval()
            held_out = torch.stack(
                [
                    torch.stack(vae_loss(*_first_and_rest(net(x), x))) * len(x)
                    for x in val.split(500)
                ]
            ).sum(0) / len(val)
        for name, value in zip(
            history, [*(total / steps).tolist(), *held_out.tolist()], strict=True
        ):
            history[name].append(value)
        if not math.isfinite(history["train_rec"][-1]):
            raise RuntimeError("the loss is no longer a number")
        if epoch == 1 or epoch % 5 == 0:
            print(
                f"epoch {epoch:3}  training {history['train_rec'][-1]:6.1f} + KL "
                f"{history['train_kl'][-1]:5.1f}   validation {history['val_rec'][-1]:6.1f} + KL "
                f"{history['val_kl'][-1]:5.1f}   {time.perf_counter() - began:4.0f} s"
            )
    return history


def _first_and_rest(answer, x):
    scores, mu, log_var = answer
    return scores, x, mu, log_var


@torch.inference_mode()
def sample_vae(net: VAE, z: torch.Tensor) -> torch.Tensor:
    """Latent points -> pictures from 0 to 1, n x 64 x 64, on the CPU."""
    parts = [torch.sigmoid(net.decode(part))[:, 0].cpu() for part in z.split(500)]
    return torch.cat(parts)
