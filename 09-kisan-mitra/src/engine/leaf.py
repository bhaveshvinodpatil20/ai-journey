"""The leaf check: Fasal Doctor behind a threshold. It says "possible", or that it isn't sure.

Fasal Doctor is right on 28.8% of field photos (02-fasal-doctor/README.md). See ADR 0005.
"""

import io
import json
from dataclasses import dataclass

import numpy as np

from src.engine import replies

MODEL = ("ai-journey-india/fasal-doctor-efficientnet-b0", "v0.1.0", "model.safetensors")
SIDE = 224
# In notebooks/01_engine_eval.ipynb no threshold makes Fasal Doctor right in 60% of the field photos
# where it names a disease. So, as ADR 0005 says, it names none. With a better model, put a number
# here, and the bot says "this may be ..." above it.
THRESHOLD: float | None = None

# The Hindi names are those of 02 Fasal Doctor.
HINDI = {
    "corn_gray_leaf_spot": "मक्के में धूसर पत्ती धब्बा रोग",
    "corn_common_rust": "मक्के में रतुआ रोग",
    "corn_northern_leaf_blight": "मक्के में उत्तरी पत्ती झुलसा रोग",
    "pepper_bacterial_spot": "शिमला मिर्च में जीवाणु धब्बा रोग",
    "potato_early_blight": "आलू में अगेती झुलसा रोग",
    "potato_late_blight": "आलू में पछेती झुलसा रोग",
    "tomato_bacterial_spot": "टमाटर में जीवाणु धब्बा रोग",
    "tomato_early_blight": "टमाटर में अगेती झुलसा रोग",
    "tomato_late_blight": "टमाटर में पछेती झुलसा रोग",
    "tomato_leaf_mold": "टमाटर में पत्ती फफूंद रोग",
    "tomato_septoria_leaf_spot": "टमाटर में सेप्टोरिया पत्ती धब्बा रोग",
    "tomato_spider_mites": "टमाटर में मकड़ी (माइट) का हमला",
    "tomato_target_spot": "टमाटर में गोल धब्बा रोग",
    "tomato_yellow_leaf_curl": "टमाटर में पीला पत्ती मरोड़ रोग",
    "tomato_mosaic_virus": "टमाटर में मोज़ेक रोग",
}


@dataclass(frozen=True)
class LeafResult:
    text: str  # what the farmer hears
    guess: str  # the model's first choice, for our logs only
    confidence: float
    named: bool  # did we say the disease?


def say(guess: str, confidence: float, threshold: float | None = THRESHOLD) -> LeafResult:
    """From a guess and its confidence to careful words."""
    sure = threshold is not None and confidence >= threshold
    if not sure:
        text = replies.LEAF_UNSURE
    elif guess.endswith("_healthy"):
        text = replies.LEAF_HEALTHY
    else:
        text = replies.LEAF_POSSIBLE.format(disease=HINDI[guess])
    named = sure and not guess.endswith("_healthy")
    return LeafResult(f"{text} {replies.LEAF_ALWAYS}", guess, confidence, named)


class LeafCheck:
    def __init__(self, device: str = "cpu", weights: str | None = None):
        import torch
        from safetensors import safe_open
        from torch import nn
        from torchvision.models import efficientnet_b0

        if weights is None:
            from huggingface_hub import hf_hub_download

            weights = hf_hub_download(MODEL[0], MODEL[2], revision=MODEL[1])
        with safe_open(weights, framework="pt") as file:
            self.labels = json.loads(file.metadata()["labels"])
            state = {name: file.get_tensor(name) for name in file.keys()}
        # The network of 02-fasal-doctor/src/transfer.py, with the same names for its parts.
        net = nn.Module()
        net.features = efficientnet_b0(weights=None).features
        net.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(1280, 19)
        )
        net.load_state_dict(state)
        self.torch, self.device, self.net = torch, device, net.to(device).eval()

    def probabilities(self, squares: np.ndarray) -> np.ndarray:
        """uint8 photos, n x side x side x 3 -> n x 19 probabilities."""
        torch = self.torch
        x = torch.tensor(np.asarray(squares)).to(self.device).permute(0, 3, 1, 2).float() / 255
        x = torch.nn.functional.interpolate(x, (SIDE, SIDE), mode="bilinear", antialias=True)
        mean = torch.tensor((0.485, 0.456, 0.406), device=self.device).view(1, 3, 1, 1)
        std = torch.tensor((0.229, 0.224, 0.225), device=self.device).view(1, 3, 1, 1)
        with torch.inference_mode():
            return self.net.head(self.net.features((x - mean) / std)).softmax(1).cpu().numpy()

    def check(self, photo: bytes) -> LeafResult:
        """Raises OSError if the bytes are not a photo."""
        from PIL import Image, ImageOps

        image = ImageOps.exif_transpose(Image.open(io.BytesIO(photo))).convert("RGB")
        short = min(image.size)
        left, top = (image.width - short) // 2, (image.height - short) // 2
        box = (left, top, left + short, top + short)
        square = np.asarray(image.resize((256, 256), Image.BILINEAR, box=box))
        chances = self.probabilities(square[None])[0]
        best = int(chances.argmax())
        return say(self.labels[best], float(chances[best]))
