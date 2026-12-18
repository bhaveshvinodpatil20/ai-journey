"""Turn both models into ONNX files for the page in `app/`.

    python -m src.export_onnx

Each file takes the latent numbers `z` and returns a `picture` of 64 x 64 numbers from 0 to 1. From
the VAE we only need the decoder, and from the GAN only the generator.

The weights are stored as 16-bit numbers and turned back into 32 bits when the file is opened. That
halves the download and changes the pictures by less than anyone can see.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.dcgan import Generator
from src.kolam_gen import SIDE
from src.vae import VAE
from src.weights import OUTPUTS, load_model


class Drawer(nn.Module):
    """z -> a picture from 0 to 1, whichever model is inside."""

    def __init__(self, net: VAE | Generator):
        super().__init__()
        self.net = net

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if isinstance(self.net, VAE):
            picture = torch.sigmoid(self.net.decode(z))
        else:
            picture = (self.net(z) + 1) / 2
        return picture.reshape(-1, SIDE, SIDE)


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


def export(net: VAE | Generator, path: Path) -> Path:
    torch.onnx.export(
        Drawer(net).eval(),
        (torch.zeros(1, net.latent),),
        path,
        input_names=["z"],
        output_names=["picture"],
        opset_version=18,
        dynamo=False,
    )
    halve(path)
    return path


if __name__ == "__main__":
    for kind, name in ((VAE, "kolam-kala-vae"), (Generator, "kolam-kala-dcgan")):
        folder = OUTPUTS / name
        out = export(load_model(kind, folder / "model.safetensors"), folder / "model.onnx")
        print(out, f"{out.stat().st_size / 1e6:.2f} MB")
