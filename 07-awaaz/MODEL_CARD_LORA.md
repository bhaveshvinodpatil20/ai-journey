---
license: apache-2.0
base_model: openai/whisper-small
base_model_relation: adapter
language:
  - hi
library_name: peft
pipeline_tag: automatic-speech-recognition
datasets:
  - google/fleurs
metrics:
  - wer
  - cer
tags:
  - whisper
  - lora
  - hindi
  - india
  - ai-journey
model-index:
  - name: awaaz-whisper-small-hi-lora
    results:
      - task:
          type: automatic-speech-recognition
          name: Speech recognition
        dataset:
          name: "FLEURS, hi_in, test split (our Hindi normaliser)"
          type: google/fleurs
          split: test
        metrics:
          - type: "wer"
            value: 0.261
            name: "Word error rate"
          - type: "cer"
            value: 0.092
            name: "Character error rate"
---

# Awaaz: LoRA adapter for Whisper small, Hindi

A 14 MB add-on for [openai/whisper-small](https://huggingface.co/openai/whisper-small) that teaches it to write Hindi. It is the
challenger of [Awaaz](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/07-awaaz). To use it without PEFT, take the merged
model: [awaaz-whisper-small-hi](https://huggingface.co/ai-journey-india/awaaz-whisper-small-hi).

> **About every fourth word is still wrong** on a test of read-aloud Hindi, often by only one sign (हैं/है). Names and numbers are
> the weakest. Let a person check the text before anything depends on it.

## Model

| | |
|---|---|
| Version | `v0.1.0` |
| Built by | [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) |
| Architecture | Whisper small: an encoder that listens and a decoder that writes, 12 layers each. LoRA with rank 32 and alpha 64 next to the query and value matrices of every attention layer |
| Size | 3.5 million parameters, 14 MB, on top of Whisper small with 242 million |
| Input | Up to 30 seconds of speech, 16 kHz, one channel |
| Output | Hindi text in Devanagari, with punctuation |

## Intended use

- **Made for:** learning how fine-tuning speech models works, and drafts of short Hindi recordings that a person checks.
- **Not for:** medical, legal or emergency use, subtitles nobody reads first, recording people without their consent, or
  finding out who is speaking.

## Training data

The Hindi part (`hi_in`) of [FLEURS](https://huggingface.co/datasets/google/fleurs) by Conneau and others at Google (2022),
[arXiv:2205.12446](https://arxiv.org/abs/2205.12446), CC BY 4.0: Wikipedia sentences, read aloud. The official splits: 2,115 clips
(6.7 hours) for training, without 5 that are longer than 30 seconds; 239 to choose the epoch; 418 for the test. It learned the text
with its punctuation (`raw_transcription`).

## Training

One RTX 3050 Ti laptop GPU (4 GB), fp16 with gradient checkpointing, at most 2.2 GB of GPU memory. AdamW with a learning rate of 1e-3
(50 steps up, then a cosine down), batches of 8 with one step after every second batch, SpecAugment. Four epochs in 27 minutes; we
kept the third, with the lowest word error rate on the dev clips. 3.5 million numbers were trained, 1.4% of all.

## Evaluation

The 418 test clips of FLEURS Hindi, greedy decoding:

| | Word error rate (WER) | Character error rate (CER) |
|---|---|---|
| Whisper tiny | 1.885 (1.610 to 2.195) | 1.672 |
| Whisper base | 1.572 (1.376 to 1.755) | 1.409 |
| Whisper small, before | 0.806 (0.718 to 0.898) | 0.471 |
| **This model** | **0.261** (0.249 to 0.274) | **0.092** |

In brackets: where 95% of the scores fall when the clips are drawn again at random. Above 1 means more mistakes than words: tiny and
base write Hindi mostly in Latin letters, and get stuck in loops.

**Don't compare these numbers with other papers.** Whisper's own normaliser breaks Hindi words apart at every vowel sign. Ours keeps
them, and treats only punctuation, digits (१२ and 12), the optional nukta (ज़ and ज) and spaces alike:
[`normalize_hi.py`](https://github.com/bhaveshvinodpatil20/ai-journey/blob/main/07-awaaz/src/normalize_hi.py).

| Written exactly right | Words | Before | This model |
|---|---|---|---|
| Names | 198 | 19% | 37% |
| English words in Hindi | 250 | 16% | 40% |
| Numbers | 99 | 12% | 53% |
| All other words | 9,768 | 48% | 78% |

With artificial noise the WER goes from 0.23 (none) to 0.31 (10 dB) and 0.55 (0 dB, noise as loud as the voice), on 70 of the clips.
On a laptop GPU it needs 0.14 seconds for one second of speech. Details are in
[the evaluation notebook](https://github.com/bhaveshvinodpatil20/ai-journey/blob/main/07-awaaz/notebooks/03_evaluation.ipynb).

## Limits and bias

- **Only tested on reading aloud, in quiet rooms.** We haven't tested it yet on everyday speech, phone recordings, dialects or old
  voices. Expect it to do worse there.
- **It can write what nobody said.** When it doesn't understand, it still writes something that looks like a sentence.
- **Little training data:** 6.7 hours, about encyclopedia topics. Farm and household words are rare in it.
- **Hinglish** comes out in Devanagari, often misspelled.
- **Translating into English** (`task="translate"`) still works, about as badly as before, and gets stuck in 3 of 100 clips.

## How to use it

```python
import soundfile as sf
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

name = "openai/whisper-small"
processor = WhisperProcessor.from_pretrained(name)
model = WhisperForConditionalGeneration.from_pretrained(name)
model = PeftModel.from_pretrained(
    model, "ai-journey-india/awaaz-whisper-small-hi-lora", revision="v0.1.0"
)

audio, rate = sf.read("recording.wav")  # 16 kHz, one channel
features = processor(audio, sampling_rate=rate, return_tensors="pt").input_features
tokens = model.generate(input_features=features, language="hi", task="transcribe")
print(processor.batch_decode(tokens, skip_special_tokens=True)[0])
```
