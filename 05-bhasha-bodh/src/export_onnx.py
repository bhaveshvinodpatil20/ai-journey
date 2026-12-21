"""Turn the trained models into ONNX files for a browser or a phone.

    python -m src.export_onnx

Both files take the numbers of the words (GRU) or word pieces (MuRIL) of one sentence, 1 x n, and
give 60 scores. The GRU's weights are stored in 16 bits. MuRIL gets two diets:

1. Its vocabulary has 197,000 word pieces from 17 languages. We keep the pieces that Hindi and
   Hinglish can use: Devanagari, a to z and digits. For such text the answers stay the same.
2. int8: every weight becomes one of 256 steps, one byte instead of four. How large a step is
   matters. The simple way, `quantize_dynamic`, uses one step size for all the numbers that a layer
   passes on, and changed 8% of the answers on dev. `MatMulNBits` has a step size for each word
   piece and each block of 128 weights, and changes 0.3%.
"""

import copy
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src import baselines, muril
from src.weights import OUTPUTS, find_file

USEFUL = re.compile(r"(##)?[\u0900-\u097fa-z0-9]+|\[(PAD|UNK|CLS|SEP|MASK)\]")


class PlainMuril(nn.Module):
    """One sentence without padding, so the mask is always one."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits


class SmallTable(nn.Module):
    """The word vectors in int8, with a step size for each of them."""

    def __init__(self, vectors: torch.Tensor):
        super().__init__()
        size = vectors.abs().max(1, keepdim=True).values.clamp(min=1e-9) / 127
        self.register_buffer("steps", (vectors / size).round().to(torch.int8))
        self.register_buffer("size", size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.steps[ids].float() * self.size[ids]


def trim_vocabulary(model: nn.Module, tokenizer) -> tuple[nn.Module, list[str]]:
    """A copy of the model that knows only the useful word pieces, and the list of them."""
    pieces = sorted(tokenizer.get_vocab().items(), key=lambda item: item[1])
    keep = [(piece, i) for piece, i in pieces if USEFUL.fullmatch(piece)]
    model = copy.deepcopy(model).cpu()
    old = model.get_input_embeddings().weight.data
    small = nn.Embedding(len(keep), old.shape[1])
    small.weight.data = old[[i for _, i in keep]].clone()
    model.set_input_embeddings(small)
    model.config.vocab_size = len(keep)
    return model, [piece for piece, _ in keep]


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


def export_muril(model: nn.Module, tokenizer, folder: Path) -> Path:
    """Writes `model_int8.onnx` and its list of word pieces, `vocab_small.txt`."""
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    small, pieces = trim_vocabulary(model, tokenizer)
    small.set_input_embeddings(SmallTable(small.get_input_embeddings().weight.data))
    path = export(PlainMuril(small), folder / "model_int8.onnx")
    # Level 4: it also calculates in int8, which is much faster.
    quantizer = MatMulNBitsQuantizer(
        onnx.load(path), bits=8, block_size=128, is_symmetric=True, accuracy_level=4
    )
    quantizer.process()
    quantizer.model.save_model_to_file(str(path), False)
    lines = "\n".join(pieces) + "\n"
    (folder / "vocab_small.txt").write_text(lines, encoding="utf-8", newline="\n")
    return path


if __name__ == "__main__":
    for name in sys.argv[1:] or (baselines.NAME, muril.NAME):
        folder = OUTPUTS / name
        if name == baselines.NAME:
            model, _ = baselines.load_gru(
                *(find_file(name, f) for f in ("model.safetensors", "vocab.json"))
            )
            file = export_gru(model, folder / "model.onnx")
        else:
            source = find_file(name, "config.json").parent
            model = muril.AutoModelForSequenceClassification.from_pretrained(source)
            file = export_muril(model, muril.load_tokenizer(source), folder)
        print(file, f"{file.stat().st_size / 1e6:.1f} MB")
