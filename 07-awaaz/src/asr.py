"""Hindi speech to text with Whisper: load a model, transcribe, and count the mistakes."""

import os
import time
import unicodedata
from collections.abc import Sequence
from pathlib import Path

import jiwer
import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from src.data import SAMPLE_RATE
from src.normalize_hi import normalize_hi

TINY, BASE, SMALL = (f"openai/whisper-{size}" for size in ("tiny", "base", "small"))
OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
# Whisper writes at most 448 tokens, and the first four are the task: <|startoftranscript|>,
# <|hi|>, <|transcribe|> and <|notimestamps|>. Hindi needs many tokens, so we allow all the others.
MAX_NEW_TOKENS = 444


def load(name: str | os.PathLike, device: str | None = None, revision: str | None = None):
    """Return the processor and the model: fp16 on a GPU, 32-bit numbers on a CPU."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32
    options = {"revision": revision} if revision else {}
    processor = WhisperProcessor.from_pretrained(name, **options)
    model = WhisperForConditionalGeneration.from_pretrained(name, dtype=dtype, **options)
    model.generation_config.max_length = None  # we set max_new_tokens ourselves
    return processor, model.to(device).eval()


@torch.inference_mode()
def transcribe(
    processor,
    model,
    audios: Sequence[np.ndarray],
    batch_size: int = 16,
    task: str = "transcribe",
) -> list[str]:
    """Hindi speech (16 kHz) -> Hindi text, or English text with task="translate".

    Greedy: always the most likely next token. A clip is cut after 30 seconds.
    """
    texts = []
    for start in range(0, len(audios), batch_size):
        inputs = processor(
            list(audios[start : start + batch_size]),
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            return_attention_mask=True,
        )
        tokens = model.generate(
            inputs.input_features.to(model.device, model.dtype),
            attention_mask=inputs.attention_mask.to(model.device),
            language="hi",
            task=task,
            num_beams=1,
            do_sample=False,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        texts += processor.batch_decode(tokens, skip_special_tokens=True)
    return [text.strip() for text in texts]


def script_of(text: str) -> str:
    """The script most letters are in. Whisper hears Hindi, but may write it in another script."""
    names = [unicodedata.name(c, "").split()[0] for c in text if unicodedata.category(c)[0] == "L"]
    known = [
        name.title() if name in ("DEVANAGARI", "LATIN", "ARABIC") else "Other" for name in names
    ]
    return max(sorted(set(known)), key=known.count) if known else "Nothing"


def error_rates(references: Sequence[str], predictions: Sequence[str], normalize=normalize_hi):
    """WER and CER over all clips together, so that a long sentence counts more than a short one.

    Both can be above 1: a model that invents words makes more mistakes than there are words.
    """
    references = [normalize(text) for text in references]
    predictions = [normalize(text) for text in predictions]
    return {
        "wer": jiwer.wer(references, predictions),
        "cer": jiwer.cer(references, predictions),
    }


def interval(references, predictions, metric: str = "wer", draws: int = 1000, seed: int = 42):
    """Where 95% of the scores fall when the clips are drawn again at random."""
    count = {"wer": jiwer.process_words, "cer": jiwer.process_characters}[metric]
    wrong, total = [], []
    for reference, prediction in zip(references, predictions, strict=True):
        result = count(normalize_hi(reference), normalize_hi(prediction))
        wrong.append(result.substitutions + result.deletions + result.insertions)
        total.append(result.hits + result.substitutions + result.deletions)
    wrong, total = np.array(wrong), np.array(total)
    picks = np.random.default_rng(seed).integers(0, len(wrong), (draws, len(wrong)))
    return np.quantile(wrong[picks].sum(1) / total[picks].sum(1), [0.025, 0.975])


def real_time_factor(processor, model, audios: Sequence[np.ndarray]) -> float:
    """Seconds of work for one second of speech, one clip at a time. Below 1 is faster than live."""
    transcribe(processor, model, audios[:1])  # warm up
    start = time.perf_counter()
    for audio in audios:
        transcribe(processor, model, [audio])
    return (time.perf_counter() - start) / (sum(map(len, audios)) / SAMPLE_RATE)
