"""Fast checks that need no model weights: the app imports, and it turns bad recordings away."""

import runpy
from pathlib import Path

import numpy as np
import soundfile as sf

PROJECT = Path(__file__).resolve().parents[1]
APP = runpy.run_path(str(PROJECT / "app" / "app.py"), run_name="smoke")
NAME = APP["BASELINE"]


def test_app_imports_and_deletes_recordings():
    frequency, age = APP["demo"].delete_cache
    assert frequency + age <= 600  # the page says "within a few minutes"


def test_recordings_that_whisper_should_not_hear(tmp_path):
    def answer(recording):
        path = None
        if recording is not None:
            path = str(tmp_path / "clip.wav")
            sf.write(path, recording[1], recording[0])
        hindi, english, status = APP["run"](path, NAME, False)
        assert hindi == english == ""
        return status

    assert "Record or upload" in answer(None)
    assert "too short" in answer((16_000, np.ones(1_000, np.int16)))
    assert "under 30 seconds" in answer((16_000, np.ones(31 * 16_000, np.int16)))
    assert "can't hear" in answer((16_000, np.zeros(32_000, np.int16)))


def test_a_file_that_is_no_audio_gets_a_kind_answer(tmp_path):
    path = tmp_path / "clip.wav"
    path.write_text("not audio")
    assert "can't read" in APP["run"](str(path), NAME, False)[2]


def test_a_stereo_recording_at_48k_becomes_mono_at_16k():
    recording = (48_000, np.full((48_000, 2), 16_384, np.int16))
    audio = APP["prepare"](recording)
    assert audio.shape == (16_000,) and audio.dtype == np.float32
    assert np.allclose(audio[4_000:12_000], 0.5, atol=0.01)


def test_the_source_keeps_our_promises():
    """Nothing is stored, and nothing is imported from outside app/: only app/ is deployed."""
    source = (PROJECT / "app" / "app.py").read_text(encoding="utf-8")
    assert "run_history=False" in source  # "Audio isn't stored", not in the browser either
    assert "from src" not in source and "from common" not in source


def test_loops_are_noticed():
    assert APP["is_stuck"]("The news of " * 10)
    assert not APP["is_stuck"]("टेलीविजन रिपोर्टों में सफेद धुआँ दिखाया गया है।")
