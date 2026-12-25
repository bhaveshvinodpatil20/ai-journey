"""Speech out: Kokoro-82M, an open text-to-speech model with four Hindi voices.

Licences, checked on 2026-12-25: the model and its code are Apache-2.0. It gets its sounds from
espeak-ng, which is GPL-3.0 and runs as a separate library that we don't ship in this repo.
"""

import numpy as np

from src.speech.say import sentences, speakable

MODEL = ("hexgrad/Kokoro-82M", "f3ff3571791e39611d31c381e3a41a3af07b4987")
VOICES = ("hf_alpha", "hf_beta", "hm_omega", "hm_psi")
VOICE = "hf_beta"  # the clearest at a calm speed; see the README
RATE = 24_000
PAUSE = 0.25  # seconds between two sentences


def trim(audio: np.ndarray, quiet: float = 0.02, keep: float = 0.05) -> np.ndarray:
    """Kokoro leaves about half a second of silence at both ends of a sentence."""
    loud = np.flatnonzero(np.abs(audio) > quiet)
    if not len(loud):
        return audio[:0]
    margin = int(keep * RATE)
    return audio[max(0, loud[0] - margin) : loud[-1] + margin]


class Speaker:
    def __init__(self, device: str = "cuda", voice: str = VOICE):
        import torch
        from huggingface_hub import hf_hub_download
        from kokoro import KModel, KPipeline

        def file(name: str) -> str:
            return hf_hub_download(MODEL[0], name, revision=MODEL[1])

        self.torch, self.device, self.voice = torch, device, voice
        model = KModel(repo_id=MODEL[0], config=file("config.json"), model=file("kokoro-v1_0.pth"))
        self.model = model.to(device).eval()
        self.pipeline = KPipeline(lang_code="h", repo_id=MODEL[0], model=self.model)
        # Load every voice from the fixed version, not from whatever is newest on the Hub.
        for name in VOICES:
            pack = torch.load(file(f"voices/{name}.pt"), weights_only=True)
            self.pipeline.voices[name] = pack

    def speak(self, text: str, voice: str | None = None, speed: float = 1.0) -> np.ndarray:
        """Hindi text -> samples at 24 kHz, about 100 words a minute."""
        silence = np.zeros(int(PAUSE * RATE), dtype=np.float32)
        parts = []
        for sentence in sentences(speakable(text)):
            for result in self.pipeline(sentence, voice=voice or self.voice, speed=speed):
                if result.audio is not None:
                    parts += [trim(result.audio.float().cpu().numpy()), silence]
        return np.concatenate(parts) if parts else silence
