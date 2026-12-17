"""Grad-CAM and the transfer models. No trained weights needed."""

import numpy as np
import pytest
import torch
from torch import nn

from src.gradcam import grad_cam, overlay
from src.models import count_weights, load_model, save_model
from src.transfer import TransferNet


class Corner(nn.Module):
    """Class 0 likes bright spots, class 1 dislikes them."""

    side = 32

    def __init__(self):
        super().__init__()
        self.cam_layer = nn.AvgPool2d(8)

    def forward(self, x):
        bright = self.cam_layer(x).mean((1, 2, 3))
        return torch.stack([bright, -bright], dim=1)


def test_heat_is_where_the_evidence_is():
    x = torch.zeros(1, 3, 32, 32)
    x[:, :, :8, 24:] = 1  # a bright corner, top right
    probs, heat = grad_cam(Corner(), x)
    assert probs.argmax() == 0 and heat.shape == (32, 32)
    assert heat.max() == 1 and heat[:8, 24:].mean() > 0.6
    assert heat[16:, :16].max() == 0
    assert grad_cam(Corner(), x, target=1)[1].max() == 0  # nothing speaks for class 1


def test_overlay_leaves_cold_areas_alone():
    photo = np.full((4, 4, 3), 90, np.uint8)
    heat = np.zeros((4, 4))
    heat[0, 0] = 1
    painted = overlay(photo, heat)
    assert (painted[1:] == 90).all() and (painted[0, 0] != 90).any()


@pytest.mark.parametrize("arch", ["efficientnet-b0", "mobilenet-v3-large"])
def test_transfer_net(arch, tmp_path):
    torch.manual_seed(0)
    model = TransferNet(arch)
    everything, head = count_weights(model), count_weights(model, trainable_only=True)
    assert head == sum(p.numel() for p in model.head.parameters())
    model.unfreeze(2)
    assert head < count_weights(model, trainable_only=True) < everything

    model.train()
    assert not model.features[0].training and model.features[-1].training and model.head.training

    x = torch.rand(1, 3, 224, 224)
    save_model(model, tmp_path / "m.safetensors")
    again = load_model(tmp_path / "m.safetensors")
    torch.testing.assert_close(again(x), model.eval()(x))
    probs, heat = grad_cam(again, x)  # a frozen model can be explained too
    assert probs.shape == (19,) and heat.shape == (224, 224)
