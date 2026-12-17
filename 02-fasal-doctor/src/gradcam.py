"""Grad-CAM in a few lines: which parts of the photo made the model say this?

Selvaraju et al., 2017, https://arxiv.org/abs/1610.02391. The steps:

1. Run the photo through the network and keep the feature maps of the last convolution. Each map
   shows where one pattern was found.
2. Ask for the gradient: if this map were a bit stronger, how much would the score of the class
   rise? The average over the map is the map's weight.
3. Add up the maps with those weights, and keep only what speaks *for* the class (ReLU).
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# Dark to bright, so that it also works in grey and for colour-blind people.
COLORS = np.array(
    [[13, 8, 135], [126, 3, 168], [204, 71, 120], [248, 149, 64], [240, 249, 33]], float
)


def grad_cam(model: nn.Module, x: torch.Tensor, target: int | None = None):
    """Heatmap for one image (1 x 3 x h x w). Returns (probabilities, h x w array from 0 to 1).

    `target` is the class to explain. The default is the class the model is most sure about.
    """
    kept = {}
    hook = model.cam_layer.register_forward_hook(lambda _m, _in, out: kept.update(maps=out))
    try:
        with torch.enable_grad():
            # A frozen network has no gradients of its own, so ask for them at the input.
            scores = model(x.detach().requires_grad_(True))
            target = scores.argmax(1).item() if target is None else target
            (slope,) = torch.autograd.grad(scores[0, target], kept["maps"])
    finally:
        hook.remove()
    maps = kept["maps"].detach()
    weight = slope.mean((2, 3), keepdim=True)
    heat = F.relu((weight * maps).sum(1, keepdim=True))
    heat = F.interpolate(heat, x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    heat = heat / heat.max().clamp(min=1e-12)
    return scores.detach().softmax(1)[0].cpu().numpy(), heat.cpu().numpy()


def overlay(image: np.ndarray, heat: np.ndarray, strength=0.6) -> np.ndarray:
    """Paint a heatmap over a uint8 image of the same size. Cold areas keep the photo's colours."""
    stops = np.linspace(0, 1, len(COLORS))
    paint = np.stack([np.interp(heat, stops, COLORS[:, c]) for c in range(3)], axis=-1)
    alpha = strength * heat[..., None]
    return np.uint8(np.rint(image * (1 - alpha) + paint * alpha))
