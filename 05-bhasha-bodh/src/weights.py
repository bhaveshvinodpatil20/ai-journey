"""Where the trained models are: in `outputs/` right after training, otherwise on the Hub."""

from pathlib import Path

from huggingface_hub import hf_hub_download

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"  # git ignores this folder
VERSION = "v0.1.0"  # the tag on the Hub


def find_file(model: str, file: str) -> Path:
    local = OUTPUTS / model / file
    if local.exists():
        return local
    return Path(hf_hub_download(f"ai-journey-india/{model}", file, revision=VERSION))
