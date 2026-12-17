"""Loads one pinned model version from the Hugging Face Hub and runs it."""

from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import hf_hub_download

from src.gradcam import grad_cam, overlay
from src.labels import LABELS
from src.models import load_model
from src.preprocess import as_input, open_square
from src.settings import Settings

SIDE = 256  # the size of the training images, see src/data.py


class ModelNotReadyError(RuntimeError):
    """There is no model to serve yet."""


class Predictor:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model: Any = None

    @property
    def ready(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        """Download the weights for the configured version and build the model.

        MODEL_REPO can also be a local folder, to try a model before it is published.
        """
        s = self.settings
        if not s.model_repo:
            raise ModelNotReadyError("MODEL_REPO is empty")
        local = Path(s.model_repo) / s.model_file
        if not local.is_file():
            local = hf_hub_download(s.model_repo, s.model_file, revision=s.model_version)
        self.model = load_model(str(local))

    def predict(self, inputs: bytes) -> dict[str, Any]:
        """Take the raw bytes of one photo.

        Returns {"key", "en", "hi", "confidence", "top3": [...], "heatmap": uint8 image}.
        Raises OSError for a file that is not an image.
        """
        if not self.ready:
            raise ModelNotReadyError("the model is not loaded")
        x = as_input(open_square(inputs, SIDE)[None], self.model.side)
        probs, heat = grad_cam(self.model, x)
        photo = np.uint8(np.rint(x[0].permute(1, 2, 0).numpy() * 255))
        top3 = [
            {
                "key": LABELS[i].key,
                "en": LABELS[i].en,
                "hi": LABELS[i].hi,
                "confidence": float(probs[i]),
            }
            for i in np.argsort(probs)[::-1][:3]
        ]
        return {**top3[0], "top3": top3, "heatmap": overlay(photo, heat)}
