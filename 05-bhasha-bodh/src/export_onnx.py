"""Turn the trained models into ONNX files for a browser or a phone.

    python -m src.export_onnx

The file takes the numbers of the words of one sentence, 1 x n, and gives 60 scores. The weights
are stored in 16 bits.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from src import baselines
from src.weights import OUTPUTS, find_file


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


def export(net: nn.Module, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        net.eval(),
        (torch.tensor([[2, 3, 4, 5, 3]]),),
        path,
        input_names=["ids"],
        output_names=["scores"],
        dynamic_axes={"ids": {1: "length"}},
        opset_version=18,
        dynamo=False,
    )
    return path


def export_gru(model: baselines.IntentGRU, path: Path) -> Path:
    halve(export(model.cpu(), path))
    return path


if __name__ == "__main__":
    files = [find_file(baselines.NAME, f) for f in ("model.safetensors", "vocab.json")]
    file = export_gru(baselines.load_gru(*files)[0], OUTPUTS / baselines.NAME / "model.onnx")
    print(file, f"{file.stat().st_size / 1e6:.1f} MB")
