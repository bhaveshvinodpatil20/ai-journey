"""Audio in and out of a chat: Telegram's OGG/Opus voice notes <-> 16 kHz samples.

libsndfile (the `soundfile` package) reads and writes OGG/Opus itself, so nobody needs ffmpeg.
"""

import io
import math

import numpy as np
import soundfile as sf

RATE = 16_000  # what Whisper hears
MIN_SECONDS, MAX_SECONDS = 0.5, 30.0  # Whisper hears 30 seconds at a time
SILENCE = 0.005
OPUS_RATES = (8_000, 12_000, 16_000, 24_000, 48_000)


class AudioError(ValueError):
    """We can't use this recording. `reason`: unreadable, short, long or silent."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def resample(audio: np.ndarray, rate: int, to: int = RATE) -> np.ndarray:
    from scipy.signal import resample_poly

    if rate == to or not len(audio):
        return audio.astype(np.float32)
    divisor = math.gcd(rate, to)
    return resample_poly(audio, to // divisor, rate // divisor).astype(np.float32)


def read_samples(data: bytes) -> np.ndarray:
    """Our own voice reply -> 16 kHz samples for the player of the Space."""
    audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return (resample(audio.mean(axis=1), rate) * 32767).clip(-32768, 32767).astype(np.int16)


def read_voice(data: bytes) -> np.ndarray:
    """The bytes of a voice note (OGG/Opus, WAV, FLAC, MP3) -> one channel at 16 kHz."""
    try:
        audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError) as error:
        raise AudioError("unreadable") from error
    seconds = len(audio) / rate
    if seconds < MIN_SECONDS:
        raise AudioError("short")
    if seconds > MAX_SECONDS:
        raise AudioError("long")
    audio = resample(audio.mean(axis=1), rate)
    if float(np.abs(audio).max()) < SILENCE:  # Whisper invents words when it hears nothing
        raise AudioError("silent")
    return audio


def _write(audio: np.ndarray, rate: int, **kind) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, np.clip(audio, -1, 1), rate, **kind)
    return buffer.getvalue()


def to_wav(audio: np.ndarray, rate: int = RATE) -> bytes:
    return _write(audio, rate, format="WAV", subtype="PCM_16")


def to_voice(audio: np.ndarray, rate: int) -> bytes:
    """Samples -> OGG/Opus, the only format that Telegram shows as a voice note."""
    if rate not in OPUS_RATES:
        audio, rate = resample(audio, rate, 48_000), 48_000
    return _write(audio, rate, format="OGG", subtype="OPUS")
