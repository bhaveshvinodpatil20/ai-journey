"""The baseline: a small convolutional network that starts from random weights.

`notebooks/01_cnn_from_scratch.ipynb` trains it.
"""

import torch
from torch import nn


def block(inputs: int, outputs: int) -> nn.Sequential:
    """Two rounds of convolution, batch norm and ReLU, then halve the width and height."""
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class ScratchCNN(nn.Module):
    """128 -> 64 -> 32 -> 16 -> 8 pixels, then the average of each feature map -> 19 scores.

    Takes RGB images with values from 0 to 1, n x 3 x 128 x 128.
    """

    arch = "scratch-cnn"
    side = 128

    def __init__(self, classes=19, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x * 2 - 1))  # the network likes values around zero

    @property
    def cam_layer(self) -> nn.Module:
        """The last layer that still knows *where* something is. Grad-CAM looks here."""
        return self.features[-1][-2]  # the ReLU before the last pooling: a 16 x 16 map
