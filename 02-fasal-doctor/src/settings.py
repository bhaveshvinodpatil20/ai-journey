"""Settings of the demo app. Environment variables can change them."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    model_repo: str = "ai-journey-india/fasal-doctor-efficientnet-b0"  # or a local folder
    model_version: str = "v0.1.0"  # a tag on the Hub
    model_file: str = "model.safetensors"
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model_repo=os.getenv("MODEL_REPO", cls.model_repo),
            model_version=os.getenv("MODEL_VERSION", cls.model_version),
            model_file=os.getenv("MODEL_FILE", cls.model_file),
            log_level=os.getenv("LOG_LEVEL", cls.log_level).upper(),
        )
