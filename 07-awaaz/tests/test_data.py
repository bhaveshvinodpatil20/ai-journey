import numpy as np
import pytest
import soundfile as sf

from src.data import load_fleurs, read_audio, to_16k_mono
from src.normalize_hi import normalize_hi


def test_stereo_at_48k_becomes_mono_at_16k():
    audio = to_16k_mono(np.zeros((48_000, 2)), 48_000)
    assert audio.shape == (16_000,) and audio.dtype == np.float32


def test_a_file_can_be_read_from_a_path_or_from_bytes(tmp_path):
    path = tmp_path / "tone.wav"
    sf.write(path, 0.5 * np.sin(np.arange(16_000) / 20), 16_000)
    assert np.array_equal(read_audio(path), read_audio(path.read_bytes()))


@pytest.mark.heavy
def test_fleurs_has_the_official_splits():
    parts = {split: load_fleurs(split) for split in ("train", "dev", "test")}
    assert [len(rows) for rows in parts.values()] == [2120, 239, 418]
    texts = {split: set(map(normalize_hi, rows.text)) for split, rows in parts.items()}
    assert not texts["train"] & texts["test"] and not texts["dev"] & texts["test"]
