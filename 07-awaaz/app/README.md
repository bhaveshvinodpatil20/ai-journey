---
title: Awaaz
emoji: 🎙️
colorFrom: yellow
colorTo: green
sdk: gradio
sdk_version: 6.33.1
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Turns spoken Hindi into text
models:
  - ai-journey-india/awaaz-whisper-small-hi
  - openai/whisper-base
thumbnail: https://huggingface.co/spaces/ai-journey-india/README/resolve/main/assets/awaaz.png
---

Speak Hindi, or upload a recording, and read it in Devanagari. An English translation is optional.

Built by [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) as part of
[ai-journey](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/07-awaaz). Our models are in the
[ai-journey-india](https://huggingface.co/ai-journey-india) organisation.

- **Two models to compare.** *Fine-tuned* is Whisper small, which we taught Hindi with LoRA:
  [ai-journey-india/awaaz-whisper-small-hi](https://huggingface.co/ai-journey-india/awaaz-whisper-small-hi), version `v0.1.0`,
  with its model card. *Baseline* is [openai/whisper-base](https://huggingface.co/openai/whisper-base) as it is (Apache-2.0).
- **The English translation is rough,** with either model. We taught ours to write Hindi, not to translate.
- **At most 30 seconds,** because Whisper hears 30 seconds at a time.
- **It makes mistakes,** above all with names, numbers and noise, and it can write words that nobody said. Check the text before
  you use it.
- **GPU time.** Each recording uses a few seconds of your daily free GPU time on Hugging Face. Logging in gives you more.
- **Audio isn't stored.** Your recording is sent to this Space to be transcribed, and its
  temporary copy is deleted within a few minutes.

Our own code is MIT.
