"""Settings of the gateway, from environment variables or the .env file of this folder."""

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def load_env() -> None:
    """Read .env, but never over a variable that is set already."""
    from dotenv import load_dotenv

    load_dotenv(PROJECT / ".env")


def parse_keys(text: str) -> dict[str, str]:
    """From "bot:abc,raj:def" to {"abc": "bot", "def": "raj"}. Two keys may have the same name, so
    that a new one can work next to the old one while we change it."""
    keys = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        name, _, key = part.partition(":")
        if not name or len(key) < 24:
            raise ValueError("API_KEYS must look like name:key, with keys of 24 characters or more")
        keys[key] = name
    return keys


@dataclass(frozen=True)
class Settings:
    api_keys: dict[str, str] = field(default_factory=dict, repr=False)
    user_salt: str = field(default="", repr=False)
    hf_token: str = field(default="", repr=False)
    backend: str = "space"  # or "local"
    index: str = "public"  # what the local engine reads; the Space only has the public one
    space: str = "rajpatil1390/kisan-mitra"
    timeout: float = 90.0  # seconds for one answer from the Space, with its queue
    per_minute: int = 6
    per_day: int = 60
    log_dir: str = "logs"
    log_questions: bool = False
    commit: str = "unknown"

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ.get
        return cls(
            api_keys=parse_keys(env("API_KEYS", "")),
            user_salt=env("USER_SALT", ""),
            hf_token=env("HF_TOKEN", ""),
            backend=env("BACKEND") or cls.backend,
            index=env("KISAN_INDEX") or cls.index,
            space=env("SPACE") or cls.space,
            timeout=float(env("SPACE_TIMEOUT") or cls.timeout),
            per_minute=int(env("RATE_PER_MINUTE") or cls.per_minute),
            per_day=int(env("RATE_PER_DAY") or cls.per_day),
            log_dir=env("LOG_DIR") or cls.log_dir,
            log_questions=env("LOG_QUESTIONS", "") == "1",
            commit=env("GIT_COMMIT") or cls.commit,
        )
