"""Loads one pinned model version from the Hugging Face Hub and runs it."""

from typing import Any

from huggingface_hub import hf_hub_download

from src.settings import Settings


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
        """Download the weights for the configured version and build the model."""
        s = self.settings
        if not s.model_repo:
            raise ModelNotReadyError("MODEL_REPO is not set")
        weights = hf_hub_download(s.model_repo, s.model_file, revision=s.model_version)
        self.model = self.build(weights)

    def build(self, weights_path: str) -> Any:
        # TODO: create the network, load weights_path into it, and return it in eval mode.
        raise ModelNotReadyError("Predictor.build is not written yet")

    def predict(self, inputs: str) -> Any:
        """Take stops as JSON, for example [[2, 3], [5, 1]].

        Returns {"order": list[int]}  # stop indexes in visiting order
        """
        if not self.ready:
            raise ModelNotReadyError("the model is not loaded")
        # TODO: preprocess, run the model, postprocess.
        raise ModelNotReadyError("Predictor.predict is not written yet")
