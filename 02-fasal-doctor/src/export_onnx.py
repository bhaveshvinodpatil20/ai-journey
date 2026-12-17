"""Turn the best model into one ONNX file for the browser demo in `web/`.

    python -m src.export_onnx outputs/fasal-doctor-efficientnet-b0

The file has two outputs: the 19 probabilities, and a 7 x 7 heatmap for every class. A browser can't
compute gradients, but this network doesn't need them. After the last convolution come only an
average and one linear layer, so the gradient that Grad-CAM asks for *is* the weight of that layer
(divided by 49). `tests/test_web.py` checks that both ways give the same heatmap.

The weights are stored as 16-bit numbers and turned back into 32 bits when the file is opened. That
halves the download and changes the answers by less than anyone can see.
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.models import load_model


class WithHeatmaps(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor):
        maps = self.net.features((x - self.net.mean) / self.net.std)
        weight = self.net.head[-1].weight[:, :, None, None]
        return self.net.head(maps).softmax(1), F.relu(F.conv2d(maps, weight))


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
        tensor.CopyFrom(numpy_helper.from_array(values.astype(np.float16), f"{name}_fp16"))
        casts.append(helper.make_node("Cast", [f"{name}_fp16"], [name], to=TensorProto.FLOAT))
    for k, node in enumerate(casts):
        graph.node.insert(k, node)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def export(model: nn.Module, path: Path) -> Path:
    torch.onnx.export(
        WithHeatmaps(model).eval(),
        (torch.zeros(1, 3, model.side, model.side),),
        path,
        input_names=["photo"],
        output_names=["probs", "heat"],
        opset_version=18,
        dynamo=False,
    )
    halve(path)
    return path


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    out = export(load_model(folder / "model.safetensors"), folder / "model.onnx")
    print(out, f"{out.stat().st_size / 1e6:.2f} MB")
