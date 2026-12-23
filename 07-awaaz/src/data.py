"""The Hindi part of FLEURS, and audio files as Whisper wants them: 16 kHz, one channel."""

import csv
import io
from functools import cache
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from huggingface_hub import hf_hub_download

REPO = "google/fleurs"
REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"  # checked 2026-12-23
SPLITS = {"train": "train", "dev": "validation", "test": "test"}  # our name: the name on the Hub
SAMPLE_RATE = 16_000


def to_16k_mono(audio: np.ndarray, rate: int) -> np.ndarray:
    """Any sample rate and number of channels -> 16 kHz, one channel, float32."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly

        divisor = gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // divisor, rate // divisor)
    return audio.astype(np.float32)


def read_audio(source: str | Path | bytes) -> np.ndarray:
    """Read a WAV, FLAC, MP3 or OGG file (WhatsApp voice notes are OGG)."""
    audio, rate = sf.read(io.BytesIO(source) if isinstance(source, bytes) else source)
    return to_16k_mono(audio, rate)


@cache
def load_fleurs(split: str) -> pd.DataFrame:
    """The official split: id, seconds, gender, audio (the bytes of a WAV file) and text.

    `text` is FLEURS's raw_transcription, with its punctuation. Several people read each sentence,
    so an id can come up more than once, but never in two splits.
    """
    file = f"parquet-data/hi_in/{SPLITS[split]}-00000-of-00001.parquet"
    path = hf_hub_download(REPO, file, repo_type="dataset", revision=REVISION)
    rows = pd.read_parquet(path, columns=["id", "num_samples", "audio", "raw_transcription"])
    return pd.DataFrame(
        {
            "id": rows["id"],
            "seconds": rows["num_samples"] / SAMPLE_RATE,
            "audio": [audio["bytes"] for audio in rows["audio"]],
            "text": rows["raw_transcription"],
        }
    )


@cache
def load_english(split: str = "test") -> dict[int, str]:
    """The same sentences in English: id -> text. FLEURS translated them all from English."""
    file = f"data/en_us/{split}.tsv"
    path = hf_hub_download(REPO, file, repo_type="dataset", revision=REVISION)
    with open(path, encoding="utf-8", newline="") as lines:
        rows = csv.reader(lines, delimiter="\t", quoting=csv.QUOTE_NONE)
        return {int(row[0]): row[2] for row in rows}
