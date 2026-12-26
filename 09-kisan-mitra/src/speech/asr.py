"""Speech in: the Awaaz model of project 07, Whisper small with our Hindi LoRA merged in."""

import numpy as np

from src.speech.audio import RATE
from src.speech.names import PROMPT

MODEL = ("ai-journey-india/awaaz-whisper-small-hi", "v0.1.0")
MAX_NEW_TOKENS = 200  # 30 seconds of speech need fewer


def is_stuck(text: str) -> bool:
    """Whisper sometimes ends in a loop: "the news of the news of the news of ..."."""
    words = text.split()
    return len(words) > 20 and len(set(words)) < len(words) / 3


class Listener:
    def __init__(
        self, device: str = "cuda", model: tuple[str, str] = MODEL, prompt: str | None = PROMPT
    ):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        dtype = torch.float16 if device == "cuda" else torch.float32
        self.torch, self.device = torch, device
        self.processor = WhisperProcessor.from_pretrained(model[0], revision=model[1])
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model[0], revision=model[1], dtype=dtype
        )
        self.model.generation_config.max_length = None  # we set max_new_tokens ourselves
        self.model.to(device).eval()
        self.prompt = None
        if prompt:
            self.prompt = self.processor.get_prompt_ids(prompt, return_tensors="pt").to(device)

    def write_down(self, audio: np.ndarray) -> str:
        """16 kHz samples -> Hindi text. The words are never logged."""
        inputs = self.processor(
            audio, sampling_rate=RATE, return_tensors="pt", return_attention_mask=True
        )
        start = {} if self.prompt is None else {"prompt_ids": self.prompt}
        text = ""
        for block in ({}, {"no_repeat_ngram_size": 6}):  # the second one only after a loop
            with self.torch.inference_mode():
                tokens = self.model.generate(
                    inputs.input_features.to(self.model.device, self.model.dtype),
                    attention_mask=inputs.attention_mask.to(self.model.device),
                    language="hi",
                    task="transcribe",
                    num_beams=1,
                    do_sample=False,
                    max_new_tokens=MAX_NEW_TOKENS,
                    **start,
                    **block,
                )
            text = self.processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
            if not is_stuck(text):
                break
        return text
