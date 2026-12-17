"""The challenger: networks that already learned to see on ImageNet, with a new last layer.

`notebooks/02_transfer_learning.ipynb` trains them. The networks and their weights come from
torchvision (BSD-3-Clause).
"""

import torch
from torch import nn
from torchvision import models

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
BACKBONES = {  # name: (network, ImageNet weights, feature maps at the end)
    "efficientnet-b0": (models.efficientnet_b0, "IMAGENET1K_V1", 1280),
    "mobilenet-v3-large": (models.mobilenet_v3_large, "IMAGENET1K_V2", 960),
}


class TransferNet(nn.Module):
    """A backbone, the average of each feature map, and one new linear layer -> 19 scores.

    Takes RGB images with values from 0 to 1, n x 3 x 224 x 224. A new network has a frozen
    backbone; `unfreeze` releases its last blocks.
    """

    side = 224

    def __init__(self, arch: str, classes=19, dropout=0.3, pretrained=False):
        super().__init__()
        build, weights, channels = BACKBONES[arch]
        self.arch = arch
        self.features = build(weights=weights if pretrained else None).features
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(channels, classes)
        )
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.features.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features((x - self.mean) / self.std))

    def unfreeze(self, blocks: int) -> None:
        """Let the last `blocks` blocks of the backbone learn too."""
        self.features[-blocks:].requires_grad_(True)

    def train(self, mode=True):
        """A frozen block stays in eval mode, or its batch norm would still drift."""
        super().train(mode)
        for part in self.features:
            if not any(p.requires_grad for p in part.parameters()):
                part.eval()
        return self

    @property
    def cam_layer(self) -> nn.Module:
        """The last layer that still knows *where* something is. Grad-CAM looks here."""
        return self.features[-1]
