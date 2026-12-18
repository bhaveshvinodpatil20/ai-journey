"""Save and load weights as `safetensors`: only numbers, nothing that could run when opened."""

from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"  # git ignores this folder


def save_model(net: nn.Module, path: Path, **sizes: int) -> None:
    """`sizes` are the numbers needed to build the network again, such as latent=64."""
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = {name: value.contiguous().cpu() for name, value in net.state_dict().items()}
    save_file(weights, path, metadata={name: str(size) for name, size in sizes.items()})


def load_model(kind: type[nn.Module], path: Path) -> nn.Module:
    with safe_open(path, "pt") as file:
        net = kind(**{name: int(size) for name, size in (file.metadata() or {}).items()})
        net.load_state_dict({name: file.get_tensor(name) for name in file.keys()})
    return net.eval()


def count_weights(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


def slerp(a: torch.Tensor, b: torch.Tensor, t: float) -> torch.Tensor:
    """A point on the way from `a` (t = 0) to `b` (t = 1), walking around the middle.

    Random latent vectors all lie at about the same distance from zero, like points on a ball. The
    straight line between two of them cuts through the inside, where the model has never been.
    """
    cos = (a * b).sum(-1, keepdim=True) / (
        a.norm(dim=-1, keepdim=True) * b.norm(dim=-1, keepdim=True)
    )
    angle = torch.acos(cos.clamp(-0.9999, 0.9999))
    return (torch.sin((1 - t) * angle) * a + torch.sin(t * angle) * b) / torch.sin(angle)
