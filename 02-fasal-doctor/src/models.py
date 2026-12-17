"""Save and load any of our models. The file says which network it holds."""

import json

from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from src.labels import KEYS
from src.scratch_cnn import ScratchCNN


def count_weights(model: nn.Module, trainable_only=False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def save_model(model: nn.Module, path) -> None:
    tensors = {name: t.detach().cpu().contiguous() for name, t in model.state_dict().items()}
    meta = {"arch": model.arch, "side": str(model.side), "labels": json.dumps(KEYS)}
    save_file(tensors, path, metadata=meta)


def load_model(path) -> nn.Module:
    with safe_open(path, framework="pt") as f:
        meta, state = f.metadata() or {}, {name: f.get_tensor(name) for name in f.keys()}
    if json.loads(meta.get("labels", "[]")) != KEYS:
        raise ValueError(f"{path} was trained on a different list of classes")
    if meta["arch"] == ScratchCNN.arch:
        model = ScratchCNN(len(KEYS))
    else:
        from src.transfer import TransferNet  # needs torchvision, the small CNN does not

        model = TransferNet(meta["arch"], len(KEYS))
    model.load_state_dict(state)
    return model.eval()
