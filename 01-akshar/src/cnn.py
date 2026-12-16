"""A small convolutional network in PyTorch. `notebooks/02_cnn_pytorch.ipynb` trains it."""

import json
import math

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

ARCH = "cnn"


def block(inputs: int, outputs: int) -> nn.Sequential:
    """Two 3x3 convolutions, then halve the width and height."""
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CNN(nn.Module):
    """32x32 -> 16x16 -> 8x8 -> 4x4 -> average over each feature map -> 46 scores."""

    def __init__(self, classes=46, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save(self, path, labels: list[str]) -> None:
        tensors = {name: t.detach().cpu().contiguous() for name, t in self.state_dict().items()}
        save_file(tensors, path, metadata={"arch": ARCH, "labels": json.dumps(labels)})

    @classmethod
    def load(cls, path) -> "CNN":
        with safe_open(path, framework="pt") as f:
            state = {name: f.get_tensor(name) for name in f.keys()}
        model = cls(classes=state["head.3.bias"].numel())
        model.load_state_dict(state)
        return model.eval()


def augment(x: torch.Tensor, degrees=10.0, shift=2.0, zoom=0.1) -> torch.Tensor:
    """Turn, move and zoom every image of a batch by its own small random amount.

    There is no flip on purpose: a mirrored letter is a different shape, or no letter at all.
    """
    n, _, height, width = x.shape

    def between(limit):
        return (torch.rand(n, device=x.device) * 2 - 1) * limit

    angle, scale = between(math.radians(degrees)), 1 + between(zoom)
    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    move_x, move_y = between(2 * shift / width), between(2 * shift / height)
    theta = torch.stack(
        [torch.stack([cos, -sin, move_x], dim=1), torch.stack([sin, cos, move_y], dim=1)], dim=1
    )
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)
