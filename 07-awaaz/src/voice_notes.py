"""Check our own voice notes: is every file there, readable, long enough and loud enough?

python -m src.voice_notes

The recordings stay on our computers (git ignores them). Only transcripts.csv is in git.
"""

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

FOLDER = Path(__file__).resolve().parents[1] / "tests" / "voice_notes"
AUDIO_TYPES = (".wav", ".flac", ".ogg", ".opus", ".mp3")
MIN_SECONDS, MAX_SECONDS = 1.0, 28.0  # Whisper hears 30 seconds at a time
MIN_RATE = 16_000
SETTINGS = ("quiet", "noisy")


@dataclass(frozen=True)
class Note:
    id: str
    speaker: str  # s1, s2, ...: never a name
    setting: str  # quiet or noisy
    checked: bool  # someone listened and typed what was really said
    text: str


def load_transcripts(folder: Path = FOLDER) -> list[Note]:
    with open(folder / "transcripts.csv", encoding="utf-8-sig", newline="") as file:
        return [
            Note(
                row["id"].strip(),
                row["speaker"].strip(),
                row["setting"].strip(),
                row["checked"].strip().lower() == "yes",
                row["text"].strip(),
            )
            for row in csv.DictReader(file)
        ]


def find_audio(note_id: str, folder: Path = FOLDER) -> list[Path]:
    return [
        folder / f"{note_id}{end}" for end in AUDIO_TYPES if (folder / f"{note_id}{end}").exists()
    ]


def check_audio(path: Path) -> list[str]:
    """What is wrong with one file, in plain words. An empty list means it is fine."""
    try:
        audio, rate = sf.read(path, always_2d=True)
    except (sf.LibsndfileError, OSError) as error:
        return [f"can't be read ({error})"]
    problems = []
    seconds = len(audio) / rate
    if not MIN_SECONDS <= seconds <= MAX_SECONDS:
        problems.append(f"{seconds:.1f} s long, not {MIN_SECONDS:.0f} to {MAX_SECONDS:.0f} s")
    if rate < MIN_RATE:
        problems.append(f"only {rate} samples a second, we need {MIN_RATE} or more")
    peak = float(np.abs(audio).max()) if len(audio) else 0.0
    if peak < 0.02:
        problems.append("almost silent")
    elif np.mean(np.abs(audio) >= 0.999) > 0.001:
        problems.append("too loud, the sound is cut off")
    return problems


def check_note(note: Note, folder: Path = FOLDER) -> list[str]:
    problems = []
    if note.setting not in SETTINGS:
        problems.append("setting must be quiet or noisy")
    if not note.speaker:
        problems.append("speaker is empty (s1, s2, ...)")
    if not note.checked:
        problems.append('transcript not checked yet: listen, correct it, then write "yes"')
    if not note.text:
        problems.append("no transcript")
    files = find_audio(note.id, folder)
    if not files:
        return ["no recording yet", *problems]
    if len(files) > 1:
        problems.append("more than one file: " + ", ".join(f.name for f in files))
    return problems + check_audio(files[0])


def ready_notes(folder: Path = FOLDER) -> list[tuple[Note, Path]]:
    """The notes with a good recording and a checked transcript. Only these are scored."""
    notes = load_transcripts(folder)
    return [(n, find_audio(n.id, folder)[0]) for n in notes if not check_note(n, folder)]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    notes = load_transcripts()
    known = {note.id for note in notes}
    ready = 0
    for note in notes:
        problems = check_note(note)
        ready += not problems
        print(f"{note.id}  {'ok' if not problems else '; '.join(problems)}")
    for path in sorted(FOLDER.iterdir()):
        if path.suffix.lower() in (".m4a", ".aac", ".amr", ".3gp", ".mp4"):
            print(f"{path.name}  this format can't be read here: see the guide")
        elif path.suffix.lower() in AUDIO_TYPES and path.stem not in known:
            print(f"{path.name}  has no row in transcripts.csv")
    print(f"\n{ready} of {len(notes)} ready")
    return 0 if ready == len(notes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
