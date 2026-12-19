"""Turn the trained models into ONNX files for the demo page in `app/`.

    python -m src.export_onnx

Both files take one photo as 1 x 3 x side x side numbers from 0 to 1, and give the same two things:
`boxes`, n x 4 corners as shares of the photo, and `scores`, n x 4 classes. SSDLite still needs
non-maximum suppression after that, and `app/sadak.js` does it. RT-DETRv2 doesn't.

The weights are stored as 16-bit numbers and turned back into 32 bits when the file is opened. That
halves the download and hardly changes the answers: `tests/test_web.py` checks it.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src import rtdetr, ssdlite
from src.weights import OUTPUTS, find_file, load_weights


class PlainSSD(nn.Module):
    """SSDLite without its last step, and with the anchors built in."""

    side = ssdlite.SIDE

    def __init__(self, net: ssdlite.RoadSSD):
        super().__init__()
        self.net = net
        corners = torch.from_numpy(ssdlite.anchor_boxes())
        self.register_buffer("middle", (corners[:, :2] + corners[:, 2:]) / 2)
        self.register_buffer("size", corners[:, 2:] - corners[:, :2])

    def forward(self, photo: torch.Tensor):
        features = list(self.net.backbone(photo * 2 - 1).values())
        answer = self.net.head(features)
        shift = answer["bbox_regression"][0]
        middle = self.middle + shift[:, :2] / 10 * self.size
        half = self.size * torch.exp((shift[:, 2:] / 5).clamp(max=4)) / 2
        boxes = torch.cat([middle - half, middle + half], 1).clamp(0, 1)
        return boxes, answer["cls_logits"][0].softmax(1)[:, 1:]


class PlainDETR(nn.Module):
    side = rtdetr.SIDE

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, photo: torch.Tensor):
        answer = self.net(pixel_values=photo)
        middle, size = answer.pred_boxes[0, :, :2], answer.pred_boxes[0, :, 2:]
        boxes = torch.cat([middle - size / 2, middle + size / 2], 1).clamp(0, 1)
        return boxes, answer.logits[0].sigmoid()


def halve(path: Path) -> None:
    """Store every large float32 weight as float16, with a Cast back to float32 after it."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(path)
    graph, casts = model.graph, []
    for tensor in graph.initializer:
        if tensor.data_type != TensorProto.FLOAT or np.prod(tensor.dims) < 64:
            continue
        name, values = tensor.name, numpy_helper.to_array(tensor)
        if np.abs(values).max() > 60000:  # too large for 16 bits
            continue
        tensor.CopyFrom(numpy_helper.from_array(values.astype(np.float16), f"{name}_fp16"))
        casts.append(helper.make_node("Cast", [f"{name}_fp16"], [name], to=TensorProto.FLOAT))
    for k, node in enumerate(casts):
        graph.node.insert(k, node)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def export(plain: nn.Module, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        plain.eval(),
        (torch.rand(1, 3, plain.side, plain.side),),
        path,
        input_names=["photo"],
        output_names=["boxes", "scores"],
        opset_version=18,
        dynamo=False,
    )
    halve(path)
    return path


def load_trained(name: str) -> nn.Module:
    if name == ssdlite.NAME:
        return PlainSSD(load_weights(ssdlite.build(), find_file(name, "model.safetensors")))
    return PlainDETR(rtdetr.load_model(find_file(name, "config.json").parent))


if __name__ == "__main__":
    for name in sys.argv[1:] or (ssdlite.NAME, rtdetr.NAME):
        file = export(load_trained(name), OUTPUTS / name / "model.onnx")
        print(file, f"{file.stat().st_size / 1e6:.2f} MB")
