"""Loads one pinned model version from the Hugging Face Hub and runs it."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from src.labels import CHARS, ROMAN
from src.preprocess import preprocess_bytes
from src.settings import Settings


class ModelNotReadyError(RuntimeError):
    """There is no model to serve yet."""


class Predictor:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model: Callable[[np.ndarray], np.ndarray] | None = None
        self.arch: str | None = None
        self.commit: str | None = None  # what the version tag points to on the Hub

    @property
    def ready(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        """Download the weights for the configured version and build the model.

        MODEL_REPO can also be a local folder, to try a model before it is published.
        """
        s = self.settings
        if not s.model_repo:
            raise ModelNotReadyError("MODEL_REPO is not set")
        local = Path(s.model_repo) / s.model_file
        if local.is_file():
            self.model, self.commit = self.build(str(local)), None
            return
        weights = hf_hub_download(s.model_repo, s.model_file, revision=s.model_version)
        self.model = self.build(weights)
        self.commit = Path(weights).parent.name  # the cache keeps files under their commit

    def build(self, weights_path: str) -> Callable[[np.ndarray], np.ndarray]:
        """Return a function from one 32 x 32 image to 46 probabilities.

        The weights file says which network it holds, so the same app can serve either model.
        """
        with safe_open(weights_path, framework="numpy") as f:
            meta = f.metadata() or {}
        if json.loads(meta.get("labels", "[]")) != CHARS:
            raise ValueError(f"{weights_path} was trained on a different list of characters")
        self.arch = meta["arch"]

        if self.arch == "mlp-numpy":
            from src.numpy_mlp import MLP

            mlp = MLP.load(weights_path)
            return lambda image: mlp.forward(image[None])[0][0]

        if self.arch == "cnn":
            import torch  # slow to import, and the NumPy model does not need it

            from src.cnn import CNN

            cnn = CNN.load(weights_path)

            def run(image: np.ndarray) -> np.ndarray:
                with torch.inference_mode():
                    return cnn(torch.from_numpy(image)[None, None]).softmax(1)[0].numpy()

            return run

        raise ValueError(f"unknown architecture {self.arch!r} in {weights_path}")

    def predict(self, inputs: bytes) -> dict[str, Any]:
        """Take the raw bytes of one image file.

        Returns {"label": str, "romanisation": str, "confidence": float, "top3": [...]}.
        Raises NoInkError for a blank picture and OSError for a file that is not an image.
        """
        if not self.ready:
            raise ModelNotReadyError("the model is not loaded")
        probs = self.model(preprocess_bytes(inputs))
        top3 = [
            {"label": CHARS[i], "romanisation": ROMAN[i], "confidence": round(float(probs[i]), 4)}
            for i in np.argsort(probs)[::-1][:3]
        ]
        return {**top3[0], "top3": top3}
