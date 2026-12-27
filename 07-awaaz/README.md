# 07 · Awaaz: Hindi speech to text

> Speak Hindi and read it in Devanagari: Whisper, fine-tuned with LoRA on a 4 GB laptop GPU.

[![Live demo: Hugging Face Space](https://img.shields.io/badge/Live_demo-Hugging_Face_Space-2ea44f?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/Bhavesh2039/awaaz)
[![Model: Whisper small, Hindi](https://img.shields.io/badge/Model-Whisper_small,_Hindi-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/ai-journey-india/awaaz-whisper-small-hi)
[![Model: LoRA adapter](https://img.shields.io/badge/Model-LoRA_adapter-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/ai-journey-india/awaaz-whisper-small-hi-lora)
[![CI](https://github.com/bhaveshvinodpatil20/ai-journey/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/bhaveshvinodpatil20/ai-journey/actions/workflows/ci.yml)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-blue)](../LICENSE)
[![Weights: Apache-2.0](https://img.shields.io/badge/Weights-Apache--2.0-lightgrey)](#data-and-licence)

**▶ [Try the live demo](https://huggingface.co/spaces/Bhavesh2039/awaaz)** · version `v0.1.0`, published · part of [ai-journey](../README.md)

[![Awaaz: a short Hindi recording written down in Devanagari](screenshot.png)](https://huggingface.co/spaces/Bhavesh2039/awaaz)

*The live demo on a short clip of a synthetic voice.*

## Highlights

- **Word error rate from 0.806 to 0.261** on 418 test clips, with 6.7 hours of Hindi and 27 minutes of training on a laptop.
- **Only 1.4% extra weights:** the LoRA adapter is 14 MB, next to a 484 MB model.
- **A fair ruler for Hindi.** Whisper's usual normaliser replaces every matra with a space, so we wrote one that keeps them.

> **The main lesson:** a little of the right data beats a lot of the wrong. Whisper has heard 680,000 hours of speech, but only 12
> of them were Hindi written down as Hindi. Its small versions hear Hindi and write it in Latin letters. With 6.7 more hours and
> 1.4% extra weights, trained in 27 minutes on a laptop, the word error rate falls from 0.81 to 0.26.

## How it works

```mermaid
flowchart LR
    A["Recording<br/>up to 30 s"] --> S["Map of sounds<br/>over time"]
    S --> W["Whisper small<br/>frozen"]
    L["LoRA adapter, 14 MB<br/>trained on FLEURS Hindi"] --> W
    W --> T["Text in Devanagari"]
    T --> N["Normaliser that keeps<br/>every matra"]
    N --> M["WER and CER"]
```

<details>
<summary><b>Two models, one evaluation: baseline against challenger</b></summary>

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Raj | Bhavesh |
| **Idea** | Whisper tiny and base, exactly as they are | Whisper small, fine-tuned on Hindi with LoRA |
| **Notebook** | [01_whisper_baseline.ipynb](notebooks/01_whisper_baseline.ipynb) | [02_whisper_lora.ipynb](notebooks/02_whisper_lora.ipynb) |

</details>

<details>
<summary><b>Counting mistakes in Hindi: why we wrote our own normaliser</b></summary>

Whisper's own normaliser, which most people use for WER, replaces every vowel sign (matra) with a space. Then two different words
can look the same, and one word becomes several:

| Said | Written | Whisper's normaliser sees | WER, Whisper's | WER, ours |
|---|---|---|---|---|
| मेरी किताब | मेरा कातिब | म र क त ब, both times | 0.00 | 1.00 |
| ज़मीन सूखी है। | जमीन सूखी है | an extra piece for the nukta | 0.33 | 0.00 |
| १२ बजे आना | 12 बजे आना | different digits | 0.33 | 0.00 |

Ours, [`src/normalize_hi.py`](src/normalize_hi.py), keeps every matra. It makes five things alike: punctuation and the danda (।),
digits (१२ and 12, 1,000 and 1000), the optional nukta (ज़ and ज, but not ड़ and ड, which are different letters), spaces, and
capital letters. So **our numbers can't be compared with papers** that use Whisper's.

</details>

## Results

All on the same clips, with the same normaliser, on the same laptop (RTX 3050 Ti, 4 GB), in
[03_evaluation.ipynb](notebooks/03_evaluation.ipynb).

| | FLEURS Hindi: WER | CER | Our voice notes: WER | CER |
|---|---|---|---|---|
| Whisper tiny (baseline) | 1.885 (1.610 to 2.195) | 1.672 | not recorded yet | |
| Whisper base (baseline) | 1.572 (1.376 to 1.755) | 1.409 | not recorded yet | |
| Whisper small, as it is | 0.806 (0.718 to 0.898) | 0.471 | not recorded yet | |
| **Whisper small + LoRA** (challenger) | **0.261** (0.249 to 0.274) | **0.092** | not recorded yet | |

WER counts wrong, missing and extra words for each word that was said, CER the same with characters. Lower is better. Above 1
means more mistakes than words. In brackets: where 95% of the scores fall when the 418 clips are drawn again at random.

<details>
<summary><b>How to read this, which one ships and why, and where it goes wrong</b></summary>

| | Weights | Size in fp16 | Real-time factor, laptop GPU | On the Space (ZeroGPU) |
|---|---|---|---|---|
| Whisper tiny | 38 million | 76 MB | 0.05 | not in the app |
| Whisper base | 73 million | 145 MB | 0.06 | not timed yet |
| Whisper small | 242 million | 483 MB | 0.15 | not in the app |
| **Whisper small + LoRA** | the same | 484 MB merged, or 14 MB for the adapter alone | 0.14 | **0.13** |

Real-time factor: seconds of work for one second of speech, one clip at a time. On the laptop we timed 30 test clips. On the
Space, on 2026-12-23, six (67 seconds of speech) through its API: 0.6 to 2.5 seconds of work each. With upload and waiting for a
GPU an answer mostly took 4 to 9 seconds, but twice 36. Then the Space gave us no more GPU time, probably because our free daily
share was used up, so Whisper base is still to be timed.

**Which one ships, and why:** small + LoRA. It is the only one that writes usable Hindi, and it is as large and as fast as small
without LoRA. The app also offers Whisper base, to show the difference.

**Where it goes wrong** (418 clips, 10,315 words; the details are in the notebook):

| Written exactly right | Words | small | small + LoRA |
|---|---|---|---|
| Names | 198 | 19% | 37% |
| English words inside Hindi (प्लांट, हॉकी) | 250 | 16% | 40% |
| Numbers | 99 | 12% | 53% |
| All other words | 9,768 | 48% | 78% |

- **One sign off.** The most common mistakes are हैं → है (42 times) and के → की (14 times). That is why the CER is so much lower
  than the WER. Only 6 clips have no mistake at all.
- **Some "mistakes" are right:** यहां and यहाँ are both correct, and we count them as different.
- **Background noise** (artificial, on 70 clips): WER 0.23 without, 0.31 at 10 dB, 0.55 when the noise is as loud as the voice.
  Small without LoRA goes from 0.66 to 1.14.
- **It can invent.** A 7-second clip about a man firing at tourists became a sentence that nobody said.
- **English translation** (Whisper's second task) didn't suffer much from learning only Hindi: chrF 0.33 against 0.35. But it was
  never good, and 3 in 100 end in a loop. The app calls it rough, and tries again when it sees a loop.

</details>

## Limitations

- **Tested on read-aloud sentences only.** Our own voice notes are not recorded yet.
- **Only 6 of 418 clips have no mistake at all.** Names (37% written exactly right) and English words (40%) are the hardest.
- **Noise hurts:** WER goes from 0.23 to 0.55 when the noise is as loud as the voice.
- **It can invent** a sentence that nobody said, so check the text before you use it.
- **Our numbers can't be compared with papers** that use Whisper's normaliser.

## Lessons learned

<details>
<summary><b>What we learned, and what we would do next</b></summary>

- **Look at the output, not only at the score.** A WER of 1.9 says "useless". Reading the text says "it heard every word and wrote it
  in English letters".
- **Check the ruler first.** The usual normaliser would have hidden wrong matras and punished correct words.
- **LoRA fits where full training doesn't.** 3.5 million trained numbers, 2.2 GB of GPU memory. We had planned to use Colab and
  didn't need it.
- **Stop in time.** In the fourth pass the training loss still fell, but the dev WER rose from 0.265 to 0.282. We kept the third.
- **One example is not a measurement.** The first translation we read was a loop, so we thought LoRA had broken translating. Counted
  on 100 clips, both models loop equally often.
- **Privacy is in the defaults.** Gradio keeps every run in the visitor's browser and offers to share the recording in public. We
  switched both off, and temporary files are deleted within a few minutes.

**What we would do next:** record our voice notes and score them; add more hours with everyday speech and farm words
([IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices)); train with noise mixed in.

</details>

## Data and licence

| Dataset | Licence | Used for | Rows used |
|---|---|---|---|
| [google/fleurs](https://huggingface.co/datasets/google/fleurs), `hi_in`, revision `70bb2e84` | CC BY 4.0 (checked 2026-12-23) | Training, choosing, test | the official splits: 2,115 of 2,120 for training (5 are longer than 30 s), 239 dev, 418 test |
| [Our voice notes](tests/voice_notes/README.md), **recorded by us** | the recordings are private | Test only | 24 sentences planned, **none recorded yet** |
| [`data/word_groups.csv`](data/word_groups.csv), picked by us from the FLEURS test | MIT, like our code | Error analysis | 125 names, 141 English words |

<details>
<summary><b>How we prepared and checked the data</b></summary>

Several people read each sentence of FLEURS, but no sentence is in two splits (a test checks train and dev against test). Whisper
itself is Apache-2.0.

**The voice notes stay on our computers.** Only people who agreed are recorded, git ignores the files, and only the transcripts and
the average scores are public. [How to record them, and how to check them](tests/voice_notes/README.md).

Raw files go in `data/raw/`, which git ignores.

</details>

The code is under the [MIT License](../LICENSE). The published weights are under Apache-2.0.

## Run locally

From this folder, with the virtual environment active:

```powershell
pip install -e .. -r requirements.txt
pytest                             # fast tests, no weights or data needed
python -m src.voice_notes          # which voice notes are ready, and what is wrong with the others
python app/app.py                  # demo at http://localhost:7860, with the models from the Hub
```

<details>
<summary><b>More on running it and publishing a new version</b></summary>

Set `MODEL_DIR` to a folder that `02_whisper_lora.ipynb` saved to try your own model in the app. WAV, FLAC, MP3 and OGG work as they
are; other formats, such as M4A, need [ffmpeg](https://ffmpeg.org).

To publish a new version, from this folder:

```powershell
hf upload ai-journey-india/awaaz-whisper-small-hi outputs/awaaz-whisper-small-hi .
hf upload ai-journey-india/awaaz-whisper-small-hi MODEL_CARD_MERGED.md README.md
hf repos tag create ai-journey-india/awaaz-whisper-small-hi v0.2.0
```

The same for the adapter, with `-lora` and `MODEL_CARD_LORA.md`. Then change the version in `MODELS` in `app/app.py`.
**The demo goes up by itself** when a change to `app/` is merged:
[how](../docs/deploy-options.md#07-goes-up-by-itself).

</details>

## Project structure

```text
07-awaaz/
├── app/                      # the demo, a Gradio app
├── data/                     # splits, labels and small tables
├── notebooks/                # baseline, challenger and shared evaluation
├── src/                      # model code shared by the notebooks and the app
├── tests/                    # fast tests
├── MODEL_CARD_LORA.md        # model card on the Hub
├── MODEL_CARD_MERGED.md      # model card on the Hub
├── README.md                 # this page
├── requirements.txt          # pinned dependencies
└── screenshot.png            # the picture above
```

## Team

| Part | Built by |
|---|---|
| Baseline and demo | [Raj Patil](https://github.com/rajpatil1390) |
| Challenger, evaluation and write-up | [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) |

Built as a pair: one shared notebook compares both models, and every change is reviewed by the other person in a pull request. [How we work](../CONTRIBUTING.md).

## Credits

- **Dataset:** [FLEURS](https://huggingface.co/datasets/google/fleurs) by Google, CC BY 4.0.
- **Base model:** [Whisper small](https://huggingface.co/openai/whisper-small) by OpenAI, Apache-2.0.
- **Curriculum:** Microsoft's [AI-For-Beginners](https://github.com/microsoft/AI-For-Beginners) (MIT). Lessons behind this project: 16 RNNs · 17 Generative networks · 18 Transformers.
