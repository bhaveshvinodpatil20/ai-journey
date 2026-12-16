"""Settings read from environment variables, shared by the API and the demo app."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    model_repo: str = ""  # for example ai-journey-india/sadak-suraksha
    model_version: str = "main"  # a Hub tag such as v0.1.0: always pin it in production
    model_file: str = "model.safetensors"
    log_level: str = "INFO"
    max_upload_mb: int = 10

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model_repo=os.getenv("MODEL_REPO", cls.model_repo),
            model_version=os.getenv("MODEL_VERSION", cls.model_version),
            model_file=os.getenv("MODEL_FILE", cls.model_file),
            log_level=os.getenv("LOG_LEVEL", cls.log_level).upper(),
            max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", cls.max_upload_mb)),
        )
