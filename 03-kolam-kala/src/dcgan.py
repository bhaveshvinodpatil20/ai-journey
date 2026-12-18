"""The challenger: a DCGAN (AI-For-Beginners, lesson 10; Radford, Metz and Chintala, 2015).

Two networks play against each other. The generator draws a kolam from 100 random numbers. The
discriminator looks at a picture and says whether it is real or drawn by the generator. Each one
learns from the other's mistakes, and at the end we keep only the generator.

The generator is the one from the paper. With the paper's discriminator, ours drew the same kolam
again and again, so we changed three things there. Notebook 02 tells the story.
"""

import copy
import time

import torch
import torch.nn.functional as F
from torch import nn


class Generator(nn.Module):
    """Random numbers -> a picture from -1 to 1. Every step doubles the picture."""

    def __init__(self, latent: int = 100, width: int = 32):
        super().__init__()
        self.latent, self.width = latent, width
        w = width

        def up(a, b, stride, padding):
            layer = nn.ConvTranspose2d(a, b, 4, stride, padding, bias=False)
            return [layer, nn.BatchNorm2d(b), nn.ReLU(True)]

        self.net = nn.Sequential(  # 1 -> 4 -> 8 -> 16 -> 32 -> 64 pixels
            *up(latent, 8 * w, 1, 0),
            *up(8 * w, 4 * w, 2, 1),
            *up(4 * w, 2 * w, 2, 1),
            *up(2 * w, w, 2, 1),
            nn.ConvTranspose2d(w, 1, 4, 2, 1),
            nn.Tanh(),
        )
        self.apply(_first_weights)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z[:, :, None, None])


class Discriminator(nn.Module):
    """A picture from -1 to 1 -> one score. Above zero means "real".

    What we changed in the DCGAN discriminator:

    - `Variety` tells it how much the pictures of a batch differ, so it notices a generator that
      repeats itself.
    - It sees every picture together with its three quarter turns, on top of each other. In the
      paper's version nobody ever compares two opposite corners: the convolutions see at most 46 of
      the 64 pixels, and the last layer only adds up. Here a broken symmetry is easy to spot: the
      four layers don't match. The generator gets no such help.
    - No batch norm, because the penalty in `fit_gan` needs a score that depends on one picture.
    """

    def __init__(self, width: int = 32):
        super().__init__()
        self.width = width
        w = width

        def down(a, b):
            return [nn.Conv2d(a, b, 4, 2, 1), nn.LeakyReLU(0.2, True)]

        self.net = nn.Sequential(  # 64 -> 32 -> 16 -> 8 -> 4 -> 1 pixels
            *down(4, w),
            *down(w, 2 * w),
            *down(2 * w, 4 * w),
            *down(4 * w, 8 * w),
            Variety(),
            nn.Conv2d(8 * w + 1, 1, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        turns = [torch.rot90(x, k, (2, 3)) for k in range(4)]
        return self.net(torch.cat(turns, dim=1)).flatten()


class Variety(nn.Module):
    """Adds one more map, filled with a single number: how much do the pictures of a group differ?

    The batch is dealt into eight groups, so its size must be a multiple of eight.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        groups = x.float().reshape(-1, 8, *x.shape[1:])
        spread = (groups.var(0, correction=0) + 1e-8).sqrt().mean((1, 2, 3))
        spread = spread.repeat(len(groups))[:, None, None, None]
        return torch.cat([x, spread.expand(-1, 1, *x.shape[2:]).to(x.dtype)], dim=1)


def _first_weights(layer: nn.Module) -> None:
    """Start with small random weights, as in the DCGAN paper."""
    if isinstance(layer, nn.ConvTranspose2d):
        nn.init.normal_(layer.weight, 0, 0.02)
    elif isinstance(layer, nn.BatchNorm2d):
        nn.init.normal_(layer.weight, 1, 0.02)


def fit_gan(
    g: Generator,
    d: Discriminator,
    train: torch.Tensor,
    *,
    epochs,
    batch_size,
    lr,
    real_label=0.9,
    penalty=1.0,
    penalty_every=4,
    average=0.999,
    seed=42,
    after_epoch=None,
) -> tuple[Generator, dict]:
    """The game, in fp16 on a GPU. Pictures are n x 1 x 64 x 64, from 0 to 1, on the same device.

    Four things keep it stable:

    - **Adam with beta1 = 0.5:** less momentum, because the opponent changes all the time.
    - **Label smoothing:** the goal for real pictures is 0.9, not 1, so the discriminator never gets
      so sure that the generator has nothing left to learn from.
    - **Gradient penalty (R1):** the score may not change steeply around real pictures, because a
      teacher who is too sharp gives no useful hints. It is slow, so we do it only every fourth
      step, but four times as strong.
    - **Averaged weights:** the generator swings from step to step. We keep a slow average of its
      weights, and that is the one we use in the end.

    `after_epoch(epoch, averaged_generator)` may look at the pictures on the way.
    """
    device = train.device.type
    torch.manual_seed(seed)
    of_g = torch.optim.Adam(g.parameters(), lr=lr, betas=(0.5, 0.999))
    of_d = torch.optim.Adam(d.parameters(), lr=lr, betas=(0.5, 0.999))
    scale_g, scale_d = (
        torch.amp.GradScaler(device, init_scale=1024, enabled=device == "cuda") for _ in range(2)
    )
    slow = copy.deepcopy(g).eval().requires_grad_(False)
    steps = len(train) // batch_size
    history = {name: [] for name in ("d_loss", "g_loss", "real_score", "fake_score")}
    began, step = time.perf_counter(), 0

    def judge(pictures, goal):
        scores = d(pictures)
        goals = torch.full_like(scores, goal)
        return F.binary_cross_entropy_with_logits(scores.float(), goals.float()), scores

    for epoch in range(1, epochs + 1):
        g.train(), d.train()
        total = torch.zeros(4, device=device)
        for rows in torch.randperm(len(train), device=device)[: steps * batch_size].split(
            batch_size
        ):
            real = train[rows] * 2 - 1
            z = torch.randn(batch_size, g.latent, device=device)

            # The discriminator's turn: real ones are 0.9, the generator's are 0.
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                fake = g(z)
                loss_real, on_real = judge(real, real_label)
                loss_fake, on_fake = judge(fake.detach(), 0.0)
            steep = 0.0
            if penalty and step % penalty_every == 0:
                # In 32 bits, because a gradient of a gradient is too small for 16.
                x = real.clone().requires_grad_()
                slope = torch.autograd.grad(d(x).sum(), x, create_graph=True)[0]
                steep = penalty / 2 * penalty_every * slope.square().sum((1, 2, 3)).mean()
            scale_d.scale(loss_real + loss_fake + steep).backward()
            scale_d.step(of_d)
            scale_d.update()
            of_d.zero_grad(set_to_none=True)

            # The generator's turn: it wants its own pictures to be called real.
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                loss_g, _ = judge(fake, 1.0)
            scale_g.scale(loss_g).backward()
            scale_g.step(of_g)
            scale_g.update()
            of_g.zero_grad(set_to_none=True)
            of_d.zero_grad(set_to_none=True)  # the generator's turn left gradients here too

            step += 1
            keep = min(average, step / (step + 10))  # forget the first weights quickly
            with torch.no_grad():
                for old, new in zip(
                    slow.state_dict().values(), g.state_dict().values(), strict=True
                ):
                    if old.is_floating_point():
                        old.lerp_(new, 1 - keep)
            total += torch.stack(
                [
                    (loss_real + loss_fake).detach(),
                    loss_g.detach(),
                    on_real.detach().float().sigmoid().mean(),
                    on_fake.detach().float().sigmoid().mean(),
                ]
            )
        for name, value in zip(history, (total / steps).tolist(), strict=True):
            history[name].append(value)
        if epoch == 1 or epoch % 5 == 0:
            print(
                f"epoch {epoch:3}  discriminator loss {history['d_loss'][-1]:.2f}  generator loss "
                f"{history['g_loss'][-1]:.2f}  calls {history['real_score'][-1]:.0%} of real and "
                f"{history['fake_score'][-1]:.0%} of drawn ones real  "
                f"{time.perf_counter() - began:4.0f} s"
            )
        if after_epoch:
            after_epoch(epoch, slow)
    return slow, history


@torch.inference_mode()
def sample_gan(g: Generator, z: torch.Tensor) -> torch.Tensor:
    """Random numbers -> pictures from 0 to 1, n x 64 x 64, on the CPU."""
    return torch.cat([(g(part)[:, 0].cpu() + 1) / 2 for part in z.split(500)])
