"""Save and load the trained networks: from `outputs/` right after training, otherwise the Hub."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
from torch import nn

from src.dqn import QNetwork
from src.env import OBSERVATION

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"  # git ignores this folder
NAME = "dabbawala-dqn"
VERSION = "v0.1.0"  # the tag on the Hub


def find_file(file: str) -> Path:
    local = OUTPUTS / NAME / file
    if local.exists():
        return local
    return Path(hf_hub_download(f"ai-journey-india/{NAME}", file, revision=VERSION))


def save(network: nn.Module, file: str) -> Path:
    path = OUTPUTS / NAME / file
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in network.cpu().state_dict().items()}, path)
    return path


def load(file: str = "model.safetensors") -> QNetwork:
    state = load_file(find_file(file))
    network = QNetwork(width=state["judge.0.weight"].shape[0])
    network.load_state_dict(state)
    return network.eval()


def export_onnx(network: nn.Module, path: Path) -> Path:
    """One file for the browser: 89 numbers per day in, 8 values out (divided by 20)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        network.cpu().eval(),
        (torch.rand(2, OBSERVATION),),
        path,
        input_names=["seen"],
        output_names=["values"],
        dynamic_axes={"seen": {0: "days"}, "values": {0: "days"}},
        opset_version=18,
        dynamo=False,
    )
    return path
