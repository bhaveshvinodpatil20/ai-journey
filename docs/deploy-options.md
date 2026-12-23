# Where our demos run

**Decided on 2026-12-19**, after a test on a free Hugging Face account. Free plans change, so check the
[sources](#sources) again before you build on one.

| Project | Demo | Where |
|---|---|---|
| 01 Akshar, 02 Fasal Doctor, 03 Kolam Kala, 04 Sadak Suraksha, 05 Bhasha Bodh | A static page. The model runs in the visitor's browser | [ai-journey-india](https://huggingface.co/ai-journey-india) |
| 06 Samvidhan Saathi, 09 Kisan Mitra | A Gradio Space on ZeroGPU | Raj's account, [rajpatil1390](https://huggingface.co/rajpatil1390) |
| 07 Awaaz | A Gradio Space on ZeroGPU, [put there by GitHub](#07-goes-up-by-itself) | Bhavesh's account, [Bhavesh2039](https://huggingface.co/Bhavesh2039) |
| 08 Dabbawala DQN | Not decided. Try a static page first | |

**All models and model cards stay in the ai-journey-india organisation**, whoever hosts the demo. The organisation's card
links to every demo.

> **Decided on 2026-12-22: a free account may host only two Spaces on ZeroGPU,** and Hugging Face refused a third ("Free
> users are limited to 2 ZeroGPU Spaces"). We deleted our two test Spaces. Raj's two places go to 06, published, and to 09.
>
> **Decided on 2026-12-23: 07 goes on Bhavesh's account,** which should have two free places of its own (not tried yet). A static page with Whisper tiny is
> no way out: tiny writes Hindi in Latin letters ([the numbers](../07-awaaz/README.md#results)).

## Why

What we tried on the free account `rajpatil1390`:

| Space | Result |
|---|---|
| Static, in the organisation | **Works,** free. 01, 02 and 03 run like this |
| Gradio on **ZeroGPU**, personal account | **Works,** free. The GPU it gave us was a slice of an RTX PRO 6000 |
| Gradio on **CPU basic**, personal account | **Refused:** needs PRO |
| Gradio in the organisation | **Refused:** needs a Team plan ($20 a month for each person) |
| **Docker** | **Refused:** needs a paid plan |

A static page is the best place for a small model. It never sleeps, has no daily limit, and the photo never leaves the
phone. The models of 06, 07 and 09 are too large for that: a language model or Whisper small means hundreds of
megabytes to download.

We have not tried a real model on ZeroGPU yet, or measured how long a visitor waits when it is busy.

## How to build a ZeroGPU demo

```python
import gradio as gr
import spaces  # before torch
import torch
from transformers import AutoModelForSpeechSeq2Seq

# At the top of the file, not inside the function: Hugging Face says this is much faster.
# The weights come from our organisation, at a fixed version.
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    "ai-journey-india/MODEL", revision="v0.1.0", dtype=torch.float16
).to("cuda")


@spaces.GPU(duration=15)  # seconds. The default is 60
def transcribe(audio): ...
```

- **Only functions that use the GPU get `@spaces.GPU`.** Searching the Constitution with BM25, cleaning text or checking
  the input runs on the CPU and costs no quota. On our own computers the decorator does nothing.
- **But don't run a PyTorch model on the CPU next to one on the GPU.** In 06 the language model sat on ZeroGPU's `cuda` and
  the small search model ran on the CPU. Every call then failed in the GPU worker with "No CUDA GPUs are available". With
  every model on `cuda` and search and answer in one `@spaces.GPU` function, it works. We found this with small test apps,
  one change at a time.
- **Ask for ZeroGPU when you create the Space** (`space_hardware="zero-a10g"`). Without it the Space starts on a CPU, which
  a free account may not have for Gradio, and Hugging Face refuses to create it.
- **Don't pin our torch version.** The Space brings its own. The newest on its list is 2.13.0, and we train with 2.14.1.
- **Use the Space's Python,** 3.12.12 or 3.10.13.

### The daily quota is small

| Visitor | GPU time a day |
|---|---|
| Not logged in | 2 minutes |
| Free account | 5 minutes |
| PRO account | 40 minutes |

The time is the visitor's, not ours, and it counts for all ZeroGPU Spaces together. So:

- Set `duration` as low as the longest real request allows. Short calls also get a better place in the queue.
- Limit the input: 30 seconds of speech in 07, one question at a time in 06.
- Offer ready-made examples with stored answers (`cache_examples`), so that a first look costs nothing.
- When the quota is used up, say so in plain words, in Hindi and English, and offer to log in.
- Plan for a day without a GPU. 06 can still find and quote the Article with BM25. 07 has no such way out yet: it says so and
  asks to try again later.

### Tell people where their data goes

On our static pages nothing leaves the phone. On a Space, the question or the recording goes to a server. Say so on the
page, above all for voices in 07 and 09, and don't store anything.

## 07 goes up by itself

[`deploy-awaaz.yml`](../.github/workflows/deploy-awaaz.yml) puts `07-awaaz/app` on Bhavesh's Space
[Bhavesh2039/awaaz](https://huggingface.co/spaces/Bhavesh2039/awaaz), so that nobody has to pass a token around.

- **When:** a merge to `main` that changes something in `07-awaaz/app/`. Or by hand: *Actions → Deploy Awaaz → Run workflow*.
- **What:** it uploads that folder and nothing else, so `app.py` may not import from `src/` (a test checks that). A file that we
  delete in the folder is deleted on the Space too. The commit on the Space names the commit here.
- **The first time** it creates the Space, as a Gradio Space on ZeroGPU.
- **First publish the model, then merge:** the app loads `ai-journey-india/awaaz-whisper-small-hi` at a fixed version.

**The token.** Bhavesh makes it on Hugging Face under *Settings → Access Tokens*, as a **fine-grained** token that may only write
to the repos in his own account. He saves it here under *Settings → Secrets and variables → Actions* as `HF_TOKEN_BHAVESH`.
Only he can: it needs admin rights on this repo. Only the upload step gets it, as an environment variable. It is never printed
and never in a file, and GitHub doesn't give it to pull requests from forks. If it ever leaks, revoke it on Hugging Face first,
then save a new one here.

**Going back:** revert the commit on `main` with a pull request; the merge puts the old app back.

## The README of each Space

The demo is on one person's account, but it is the work of both. Every Space on our own accounts starts with this:

```markdown
---
title: Awaaz
sdk: gradio
app_file: app.py
license: mit
short_description: Turns spoken Hindi into text
models:
  - ai-journey-india/MODEL
---

Built by [Raj](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) as part of
[ai-journey](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/07-awaaz).

**Models:** [ai-journey-india/MODEL](https://huggingface.co/ai-journey-india/MODEL), version `v0.1.0`.

**Your recording is sent to this Space to be transcribed. We don't keep it.**
```

The line `models:` also makes the Space show up on the model's page. If the account ever goes, so does the demo. So
everything it needs stays in this repo, and anyone can put it up again.

## Other places we looked at

| | Good | Why not |
|---|---|---|
| Streamlit Community Cloud | free | no GPU, up to 2.7 GB of memory, sleeps after 12 hours, and we would have to rewrite the app. Only Bhavesh could deploy: it needs admin rights on this repo |
| PRO for one of us, $9 a month | 10 ZeroGPU Spaces, CPU basic, Docker | not needed for two Spaces. The easy way out if we want a third |

## Sources

Checked on 2026-12-19: [Spaces overview](https://huggingface.co/docs/hub/spaces-overview),
[ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu). Checked on 2026-12-17:
[Hugging Face prices](https://huggingface.co/pricing), and for Streamlit its
[limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app) and
[permissions](https://docs.streamlit.io/deploy/streamlit-community-cloud/status).
