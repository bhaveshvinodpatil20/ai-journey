# 05 · Bhasha Bodh: what a Hindi sentence asks for

> Type a request in Hindi or Hinglish, and it names what you want: an alarm, the weather, a song, or one of 57 other things.

[![Live demo: Hugging Face Space](https://img.shields.io/badge/Live_demo-Hugging_Face_Space-2ea44f?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/ai-journey-india/bhasha-bodh)
[![Model: MuRIL](https://img.shields.io/badge/Model-MuRIL-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/ai-journey-india/bhasha-bodh-muril)
[![Model: bi-GRU](https://img.shields.io/badge/Model-bi--GRU-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/ai-journey-india/bhasha-bodh-gru)
[![CI](https://github.com/bhaveshvinodpatil20/ai-journey/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/bhaveshvinodpatil20/ai-journey/actions/workflows/ci.yml)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-blue)](../LICENSE)
[![Weights: Apache-2.0 and MIT](https://img.shields.io/badge/Weights-Apache--2.0_and_MIT-lightgrey)](#data-and-licence)

**▶ [Try the live demo](https://huggingface.co/spaces/ai-journey-india/bhasha-bodh)** · version `v0.1.0`, published · part of [ai-journey](../README.md)

[![Bhasha Bodh: a Hindi request for a Lata Mangeshkar song, read as play music](screenshot.png)](https://huggingface.co/spaces/ai-journey-india/bhasha-bodh)

*The live demo: "play a song by Lata Mangeshkar", answered by the 1 MB model in the browser.*

## Highlights

- **0.217 to 0.850 on Hinglish:** the accuracy of word counting and of fine-tuned MuRIL on the same requests in Latin letters.
- **Honest about simple methods:** on Hindi, TF-IDF reaches 0.834 accuracy, close to MuRIL's 0.870 at a thirtieth of the size.
- **1.0 MB in the browser, 0.3 ms per sentence:** the GRU answers at once, and MuRIL is offered next to it with its size.

> **The main lesson:** on Hindi, simply counting words is almost as good as a model 30 times as large. Write the same requests in
> Latin letters, and the counting falls from 81% to 22%. MuRIL still gets 85%, because it had read both scripts before.

## How it works

```mermaid
flowchart LR
    T["Request in Hindi<br/>or Hinglish"] --> N["Same spelling rules<br/>for every model"]
    N --> G["bi-GRU, 1.0 MB<br/>reads Devanagari"]
    N --> M["MuRIL, 142.8 MB<br/>reads both scripts"]
    G --> I["60 intents"]
    M --> I
    I --> O["Three most likely requests<br/>English and Hindi"]
```

<details>
<summary><b>Two models, one evaluation: baseline against challenger</b></summary>

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Raj | Bhavesh |
| **Idea** | three steps: count words with TF-IDF, then word vectors with a map of them, then a small GRU that reads them in order | MuRIL, a BERT that has read 17 languages, fine-tuned on our 60 intents |
| **Notebook** | [01_baselines.ipynb](notebooks/01_baselines.ipynb) | [02_muril.ipynb](notebooks/02_muril.ipynb), [03_slots_ner.ipynb](notebooks/03_slots_ner.ipynb) |

All models meet in one shared notebook, [04_evaluation.ipynb](notebooks/04_evaluation.ipynb): same sentences, same metrics, same
machine. All of them get the sentences in the same spelling.

</details>

## Results

All models on the same sentences, measured in [04_evaluation.ipynb](notebooks/04_evaluation.ipynb) on one laptop (CPU: 8 cores,
16 threads):

| | TF-IDF + logistic regression | word2vec average + logistic regression | bi-GRU | MuRIL |
|---|---|---|---|---|
| **Hindi test**, macro-F1 | 0.787 (0.765 to 0.809) | 0.685 (0.660 to 0.711) | 0.784 (0.760 to 0.814) | **0.839** (0.818 to 0.866) |
| **Hindi test**, accuracy | 0.834 (0.820 to 0.848) | 0.753 (0.737 to 0.769) | 0.821 (0.807 to 0.835) | **0.870** (0.857 to 0.882) |
| Hindi test, F1 on the 10 rarest | 0.543 | 0.369 | 0.567 | **0.668** |
| Ours in Devanagari, accuracy | 0.808 (0.742 to 0.875) | 0.742 (0.667 to 0.808) | 0.817 (0.750 to 0.883) | **0.933** (0.883 to 0.975) |
| **Ours in Hinglish**, macro-F1 | 0.197 (0.126 to 0.243) | 0.042 (0.008 to 0.065) | 0.253 (0.170 to 0.298) | **0.835** (0.757 to 0.881) |
| **Ours in Hinglish**, accuracy | 0.217 (0.142 to 0.300) | 0.050 (0.017 to 0.092) | 0.267 (0.183 to 0.350) | **0.850** (0.783 to 0.908) |
| Size | 31.8 MB | 1.3 MB | 2.0 MB | 950 MB |
| Browser file | - | - | **1.0 MB** | 142.8 MB (int8) |
| CPU time for one sentence, p95 | 1.4 ms | **0.1 ms** | 1.4 ms | 28.6 ms |
| CPU time with ONNX, p95 | - | - | **0.3 ms** | 9.6 ms |
| In a browser on the same laptop, median and p95 | - | - | **0.2 and 0.3 ms** | 178 and 206 ms |

<details>
<summary><b>How to read this, which one ships and why, and where it goes wrong</b></summary>

**Hindi test:** the 2,974 official test sentences of MASSIVE. **Ours:** 120 sentences [written by us](tests/README.md), each one in
both scripts. **macro-F1** is the average over all intents, so a rare one counts as much as a common one. In brackets: where 95% of
the scores fall when we draw the test sentences again at random. The size of the two logistic regressions is that of the saved
Python objects.

**Which one ships, and why:** both, and the page starts with the **GRU**. It answers at once and is a 1 MB download. **MuRIL** is
better everywhere, and the only one that reads Hinglish, but nobody should download 143 MB without being asked. So the page says
what the GRU can't do and offers MuRIL next to it, with its size.

**The slots** (which words are the time, the place, the song?) are a stretch goal in
[03_slots_ner.ipynb](notebooks/03_slots_ner.ipynb): F1 0.740 on the Hindi test. They are not on the page, because they would need a
second model as large as MuRIL.

**What gets mixed up:** most often `general_quirky`, the drawer for small talk and everything else, with facts, news and the
calendar. Then `calendar_set` with `calendar_query`, and `play_radio` with `play_music`. For 8% of the Hindi test, TF-IDF, the GRU and
MuRIL are all wrong. Some of those labels are odd: "आज कितनी तारीख है" (what is the date today) is labelled `calendar_query`.

</details>

## Limitations

- **The Hinglish test is small and ours:** 120 sentences that we wrote ourselves.
- **133 test sentences (4%) also stand word for word in the training.** We keep the official split and also give the scores without them.
- **No answer for "none of these".** It always names one of 60 requests to a voice assistant.
- **The small model can't read Hinglish** (0.267), and the page says so.
- **Rare requests are hard:** F1 on the 10 rarest is 0.668 with MuRIL and 0.543 with TF-IDF.

## Lessons learned

<details>
<summary><b>What we learned, and what we would do next</b></summary>

- **The domain shift again, and this time we can see its cause.** In [02](../02-fasal-doctor/README.md) the photos changed from the lab
  to the field, in [04](../04-sadak-suraksha/README.md) from other countries to India. Here only the letters change. The same 120
  requests in Devanagari are no problem for any model that can cope with the test. In Latin letters, the models that learned from our
  data alone can't read them.
- **What a model read before counts.** We taught MuRIL nothing about Hinglish. But even before our training, 97% of our Hinglish
  sentences lie closest to their own Devanagari twin in MuRIL. So what it learns about "मौसम" it also learns about "mausam".
- **Try counting first.** TF-IDF beat our word2vec average clearly, and the GRU didn't beat it. In short requests one word often gives
  everything away.
- **Pieces of words help with Hindi spelling.** "बत्तियाँ" and "बत्तियां" are two different words for a word counter, but share most of
  their pieces. Words and pieces together were best. One trap: the normal setting of scikit-learn cuts Hindi words at their vowel signs.
- **word2vec has one point for each word.** It found weekdays, cities and hours by itself. But "दो" ended up far from the other hours,
  because it also makes requests polite: "लगा दो". MuRIL gives a word another vector in each sentence.
- **Look inside when a training fails.** Our first slot model learned nothing at all. The reason was MuRIL's last layer, where all words
  of a sentence look nearly the same. One layer earlier it worked.
- **There is more than one int8.** The simple way changed 8% of MuRIL's answers. With finer steps, at nearly the same size, it was 0.3%.
- **A percentage is not a promise.** MuRIL gives at least 50% to 99% of its answers, and is right in 88% of those.

**What we would do next:** collect real Hinglish messages, with consent, instead of writing our own. Give the model an answer for "none
of these". Train one MuRIL for intents and slots together. And try turning Latin letters into Devanagari first, which might make the
1 MB model useful for Hinglish.

**For the capstone:** MASSIVE has the intents of a **voice assistant**: alarms, lights, music. [Kisan Mitra](../09-kisan-mitra/README.md)
can take over the method and the starting point, MuRIL, but not this model. Farmers ask about pests, prices, sowing and government
schemes. None of those is among the 60, only the weather is. It needs a list of **its own farm intents**, examples for each in both scripts, and an
intent for "I don't know, ask a person".

</details>

## Data and licence

| Dataset | Licence | Used for | Sentences used |
|---|---|---|---|
| [AmazonScience/massive](https://huggingface.co/datasets/AmazonScience/massive), `hi-IN`, by FitzGerald and others at Amazon (2022), [arXiv:2204.08582](https://arxiv.org/abs/2204.08582) | CC BY 4.0 (checked 2026-12-21) | Training and test | all 16,521 |
| [`tests/hinglish_test.csv`](tests/hinglish_test.csv), **written by us** | MIT, like our code | Test only | 120, each in two scripts |

<details>
<summary><b>How we prepared and checked the data</b></summary>

Requests to a voice assistant, translated from English and adapted to India, with **60 intents** and 55 kinds of slot. We use
the official split: 11,514 sentences for training, 2,033 for our choices (dev) and 2,974 for the test. The counts match the
paper.

**Very uneven.** `calendar_set` has 810 training sentences, `cooking_query` has 4. The 10 rarest:

| Intent | Training | Dev | Test |
|---|---|---|---|
| `cooking_query` | 4 | 2 | **0** |
| `music_dislikeness` | 14 | 2 | 4 |
| `audio_volume_other` | 18 | 0 | 6 |
| `iot_hue_lighton` | 22 | 5 | 3 |
| `general_greet` | 25 | 2 | 1 |
| `iot_wemo_on` | 48 | 7 | 10 |
| `music_settings` | 51 | 8 | 6 |
| `audio_volume_down` | 52 | 8 | 11 |
| `datetime_convert` | 52 | 9 | 15 |
| `iot_wemo_off` | 52 | 5 | 18 |

All 60 are in [`data/intent_counts.csv`](data/intent_counts.csv). Because `cooking_query` has no test sentence, macro-F1 on the
Hindi test is the average of 59 intents.

**What we noticed:**

- **Nearly only Devanagari, but not quite.** 949 training sentences (8%) have a word in Latin letters, mostly the name of the
  assistant, "olly". 15 have no Devanagari at all, and a few of those are romanised Hindi, such as "gaana".
- **133 test sentences (4%) also stand word for word in the training,** because people often say the same short thing. We keep
  the official split and also give the scores without them.
- **Some labels are wrong.** "बत्तियां बंद" (lights off) is labelled `iot_hue_lighton`. With 22 examples, that hurts.
- **Numbers are written as words** ("नौ बजे"), never as digits. Our Hinglish sentences have digits, as people type them.

**Our Hinglish test:** two sentences for each intent, such as "kal subah 6 baje alarm laga do", and each one again in
Devanagari. Nobody trained on them or chose anything with them. More in [tests/README.md](tests/README.md).

</details>

The code is under the [MIT License](../LICENSE). The published weights are under Apache-2.0 and MIT.

## Run locally

From this folder, with the virtual environment active:

```powershell
pip install -e .. -r requirements.txt
pytest                             # fast tests, no weights or data needed
python -m src.data                 # how often each intent occurs. Downloads MASSIVE, about 1 MB
python -m http.server -d app 8000  # the demo at http://localhost:8000
```

<details>
<summary><b>More on running it and publishing a new version</b></summary>

Everything trains on a laptop GPU with 4 GB: the GRU in about a minute, MuRIL in 14, the slots in 6.

The demo is only the static page in [`app/`](app). The models run in the visitor's browser, so the text is never uploaded. To publish a
new version, follow [CONTRIBUTING.md](../CONTRIBUTING.md#publishing) for the weights, then:

```powershell
python -m src.export_onnx          # both models for the browser
hf upload ai-journey-india/bhasha-bodh-gru outputs/bhasha-bodh-gru .
hf upload ai-journey-india/bhasha-bodh-muril outputs/bhasha-bodh-muril .
hf upload ai-journey-india/bhasha-bodh app . --repo-type space
```

Set the version tag *after* all uploads, and then in `VERSION` at the top of `app/app.js` and in `src/weights.py`. To roll back, set those
two to the last good tag.

</details>

## Project structure

```text
05-bhasha-bodh/
├── app/                      # the public demo, a static page
├── data/                     # splits, labels and small tables
├── notebooks/                # baseline, challenger and shared evaluation
├── src/                      # model code shared by the notebooks and the app
├── tests/                    # fast tests
├── MODEL_CARD_GRU.md         # model card on the Hub
├── MODEL_CARD_MURIL.md       # model card on the Hub
├── README.md                 # this page
├── requirements.txt          # pinned dependencies
└── screenshot.png            # the picture above
```

## Team

| Part | Built by |
|---|---|
| Baselines and demo | [Raj Patil](https://github.com/rajpatil1390) |
| Challenger, evaluation and write-up | [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) |

Built as a pair: one shared notebook compares both models, and every change is reviewed by the other person in a pull request. [How we work](../CONTRIBUTING.md).

## Credits

- **Dataset:** MASSIVE by FitzGerald and others at Amazon (2022), CC BY 4.0.
- **Base model:** [MuRIL](https://huggingface.co/google/muril-base-cased) by Google, Apache-2.0.
- **Curriculum:** Microsoft's [AI-For-Beginners](https://github.com/microsoft/AI-For-Beginners) (MIT). Lessons behind this project: 13 Text representation · 14 Embeddings · 16 RNNs · 18 Transformers · 19 Named entity recognition.
