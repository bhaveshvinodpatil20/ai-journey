import subprocess

import numpy as np
import pytest
import soundfile as sf

from src.voice_notes import FOLDER, Note, check_audio, check_note, load_transcripts

RATE = 16_000


def tone(seconds, loudness=0.3, rate=RATE):
    return loudness * np.sin(np.arange(int(seconds * rate)) / 20)


@pytest.mark.parametrize(
    ("audio", "rate", "problem"),
    [
        (tone(3), RATE, None),
        (tone(0.4), RATE, "s long"),
        (tone(40), RATE, "s long"),
        (tone(3, rate=8_000), 8_000, "samples a second"),
        (tone(3, loudness=0.001), RATE, "silent"),
        (np.clip(tone(3, loudness=5), -1, 1), RATE, "too loud"),
    ],
)
def test_check_audio(tmp_path, audio, rate, problem):
    path = tmp_path / "vn01.wav"
    sf.write(path, audio, rate)
    problems = check_audio(path)
    assert (not problems) if problem is None else any(problem in p for p in problems)


def test_a_file_that_is_no_audio_is_reported(tmp_path):
    path = tmp_path / "vn01.wav"
    path.write_text("not audio")
    assert "can't be read" in check_audio(path)[0]


def test_a_note_counts_only_with_a_recording_and_a_checked_transcript(tmp_path):
    good = Note("vn01", "s1", "quiet", True, "नमस्ते")
    assert check_note(good, tmp_path) == ["no recording yet"]
    sf.write(tmp_path / "vn01.wav", tone(3), RATE)
    assert check_note(good, tmp_path) == []
    assert "not checked" in check_note(Note("vn01", "s1", "quiet", False, "नमस्ते"), tmp_path)[0]


def test_our_transcripts():
    notes = load_transcripts()
    assert 20 <= len(notes) <= 30
    assert len({note.id for note in notes}) == len(notes)
    assert all(note.text for note in notes)
    assert all(note.speaker[:1] in ("", "s") and note.speaker[1:].isdigit() or not note.speaker
               for note in notes)  # fmt: skip


def test_no_recording_is_in_git():
    files = subprocess.run(
        ["git", "ls-files", "."], cwd=FOLDER, capture_output=True, text=True
    ).stdout.split()
    assert set(files) <= {"README.md", "transcripts.csv"}
