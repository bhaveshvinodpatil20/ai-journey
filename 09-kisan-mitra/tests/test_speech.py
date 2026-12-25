import numpy as np
import pytest

from src.engine.engine import Engine
from src.pipeline import BAD_AUDIO, KisanMitra
from src.speech.asr import is_stuck
from src.speech.audio import RATE, AudioError, read_voice, resample, to_voice, to_wav
from src.speech.say import UNITS, number, sentences, speakable
from src.speech.tts import trim


def tone(seconds: float, rate: int = RATE, loud: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (loud * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


@pytest.mark.parametrize("rate", [24_000, 48_000, 44_100])
def test_a_voice_note_goes_there_and_back(rate):
    data = to_voice(tone(2, rate), rate)
    assert data[:4] == b"OggS" and b"OpusHead" in data[:100]
    audio = read_voice(data)
    assert audio.dtype == np.float32 and abs(len(audio) / RATE - 2) < 0.05
    loudest = np.abs(np.fft.rfft(audio)).argmax() * RATE / len(audio)
    assert abs(loudest - 440) < 2


def test_two_channels_become_one():
    import io

    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, np.stack([tone(1), tone(1)], axis=1), RATE, format="WAV")
    assert read_voice(buffer.getvalue()).shape == (RATE,)


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"not audio", "unreadable"),
        (to_wav(tone(0.2)), "short"),
        (to_wav(tone(31)), "long"),
        (to_wav(tone(2, loud=0.0)), "silent"),
    ],
)
def test_recordings_we_cannot_use(data, reason):
    with pytest.raises(AudioError) as error:
        read_voice(data)
    assert error.value.reason == reason and reason in BAD_AUDIO


def test_resample_keeps_the_length():
    assert len(resample(tone(1, 48_000), 48_000)) == RATE


def test_there_are_a_hundred_number_words():
    assert len(UNITS) == 100 == len(set(UNITS))


@pytest.mark.parametrize(
    ("n", "words"),
    [
        (0, "शून्य"),
        (72, "बहत्तर"),
        (190, "एक सौ नब्बे"),
        (6000, "छह हज़ार"),
        (250000, "दो लाख पचास हज़ार"),
    ],
)
def test_number(n, words):
    assert number(n) == words


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("₹6,000 मिलते हैं", "छह हज़ार रुपये मिलते हैं"),
        ("1.5% और 2.0%", "एक दशमलव पाँच प्रतिशत और दो प्रतिशत"),
        ("112 पर फ़ोन करें", "एक एक दो पर फ़ोन करें"),
        ("1800-180-1551", "एक आठ शून्य शून्य, एक आठ शून्य, एक पाँच पाँच एक"),
        ("01.02.2019 से", "एक फरवरी दो हज़ार उन्नीस से"),
        ("₹2 लाख तक", "दो लाख रुपये तक"),
        ("pmkisan.gov.in पर", "सरकारी वेबसाइट पर"),
    ],
)
def test_speakable(text, spoken):
    assert speakable(text) == spoken


def test_long_sentences_are_split():
    pieces = sentences("एक दो तीन। " + "शब्द " * 60 + "।")
    assert pieces[0] == "एक दो तीन।" and all(len(piece) <= 161 for piece in pieces)


def test_trim_cuts_silence_only_at_the_ends():
    quiet = np.zeros(24_000, dtype=np.float32)
    speech = tone(1, 24_000)
    assert abs(len(trim(np.concatenate([quiet, speech, quiet]))) / 24_000 - 1.1) < 0.02
    assert len(trim(quiet)) == 0


def test_is_stuck():
    assert is_stuck("की खबर " * 20) and not is_stuck("पीएम किसान की किस्त कब आएगी")


class Listener:
    def write_down(self, audio):
        return "नमस्ते"


class Speaker:
    def __init__(self):
        self.said = []

    def speak(self, text):
        self.said.append(text)
        return tone(1, 24_000)


def test_voice_in_voice_out(fake):
    mitra = KisanMitra(Engine(fake.classifier("greeting")), Listener(), Speaker())
    response = mitra.respond(to_voice(tone(1), RATE))
    assert response.heard == "नमस्ते" and response.reply.intent == "greeting"
    assert response.voice[:4] == b"OggS" and mitra.speaker.said == [response.reply.speech]
    assert set(response.seconds) == {"listen", "think", "speak", "total"}


def test_a_broken_voice_note_gets_a_spoken_reply(fake):
    mitra = KisanMitra(Engine(fake.classifier("greeting")), Listener(), Speaker())
    response = mitra.respond(b"broken")
    assert response.reply.text == BAD_AUDIO["unreadable"] and response.voice


def test_text_needs_no_listener(fake):
    response = KisanMitra(Engine(fake.classifier("greeting"))).respond("नमस्ते", kind="text")
    assert response.voice == b"" and response.reply.intent == "greeting"
    with pytest.raises(ValueError):
        KisanMitra(None).respond("x", kind="video")
