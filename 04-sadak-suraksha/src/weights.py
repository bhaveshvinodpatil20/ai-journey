"""Save and load weights as `safetensors`: only numbers, nothing that could run when opened."""

from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
from torch import nn

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"  # git ignores this folder
VERSION = "v0.1.0"  # the tag on the Hub


def save_weights(net: nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: value.contiguous().cpu() for name, value in net.state_dict().items()}, path)


def load_weights(net: nn.Module, path: Path) -> nn.Module:
    net.load_state_dict(load_file(path))
    return net.eval()


def find_file(model: str, file: str) -> Path:
    """From `outputs/` right after training, otherwise the published version from the Hub."""
    local = OUTPUTS / model / file
    if local.exists():
        return local
    return Path(hf_hub_download(f"ai-journey-india/{model}", file, revision=VERSION))


def count_weights(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())
