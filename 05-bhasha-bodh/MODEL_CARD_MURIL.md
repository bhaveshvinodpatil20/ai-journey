---
license: apache-2.0
base_model: google/muril-base-cased
language:
  - hi
library_name: transformers
pipeline_tag: text-classification
datasets:
  - AmazonScience/massive
tags:
  - intent-classification
  - muril
  - bert
  - onnx
  - hindi
  - hinglish
  - india
  - ai-journey
widget:
  - text: कल सुबह छह बजे अलार्म लगा दो
  - text: kal mausam kaisa rahega
metrics:
  - accuracy
  - f1
model-index:
  - name: bhasha-bodh-muril
    results:
      - task:
          type: text-classification
          name: Intent classification
        dataset:
          name: "MASSIVE, hi-IN, test split"
          type: AmazonScience/massive
          split: test
        metrics:
          - type: "accuracy"
            value: 0.870
            name: "Accuracy"
          - type: "f1"
            value: 0.839
            name: "Macro-F1"
      - task:
          type: text-classification
          name: Intent classification
        dataset:
          name: "120 Hinglish sentences written by the authors"
          type: ai-journey-hinglish-120
          split: test
        metrics:
          - type: "accuracy"
            value: 0.850
            name: "Accuracy"
          - type: "f1"
            value: 0.835
            name: "Macro-F1"
---

# Bhasha Bodh: MuRIL

Works out what a sentence in Hindi or Hinglish asks for: an alarm, the weather, a song, or one of 57 other things. This is the
challenger of [Bhasha Bodh](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/05-bhasha-bodh) and the second choice in
the [demo](https://huggingface.co/spaces/ai-journey-india/bhasha-bodh).

> **It reads both scripts, although it was fine-tuned almost only on Devanagari.** On the same 120 requests it is right in 93% of cases in
> Devanagari and in 85% in Latin letters. Models that only learned from our data fall to 27% or less.

## Model

| | |
|---|---|
| Version | `v0.1.0` |
| Built by | [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) |
| Architecture | [google/muril-base-cased](https://huggingface.co/google/muril-base-cased) (Apache-2.0), a BERT for 16 Indian languages and English, with one new layer for 60 intents |
| Size | 238 million parameters, 950 MB |
| Input | One sentence of at most 64 word pieces, in Devanagari or Latin letters. Lower case, without punctuation: see below |
| Output | 60 scores, with the names of the [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) intents |

**For the browser:** `model_int8.onnx`, 143 MB, with its list of 65,198 word pieces in `vocab_small.txt`. It takes `ids`, the
numbers of the word pieces of one sentence from `[CLS]` to `[SEP]`, and gives `scores`. We dropped the word pieces of other
scripts and rounded the weights to int8. 99.5% of the answers on
the Hindi test stay the same.

## Intended use

- **Made for:** learning how a pre-trained transformer is fine-tuned, and routing simple requests in Hindi and Hinglish.
- **Not for:** anything where a wrong guess costs money, time or safety, or questions outside the 60 intents. It has no answer for
  "none of these". A farmers' assistant, for example, needs intents of its own.

## Training data

The Hindi part (`hi-IN`) of [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) by FitzGerald and others at Amazon
(2022), [arXiv:2204.08582](https://arxiv.org/abs/2204.08582), CC BY 4.0. The official split: 11,514 sentences for training, 2,033 to
choose the settings, 2,974 for the test. We put every sentence into one spelling (Unicode NFC, lower case, no punctuation).

## Training

One RTX 3050 Ti laptop GPU (4 GB), fp16, 10 epochs, 14 minutes. Batches of 16, with one step after every second batch. AdamW with a
learning rate of 1e-4 for MuRIL and 1e-3 for the pooler and the new layer. The word vectors, 151 million of the 238 million weights,
stayed frozen to save memory. We kept the epoch with the best macro-F1 on the dev sentences.

## Evaluation

2,974 test sentences in Hindi, and 120 sentences written by us, each once in Latin letters and once in Devanagari. Nobody trained
on ours or chose anything with them:

| | [bi-GRU](https://huggingface.co/ai-journey-india/bhasha-bodh-gru) | [MuRIL](https://huggingface.co/ai-journey-india/bhasha-bodh-muril) |
|---|---|---|
| **Hindi test**, macro-F1 | 0.784 (0.760 to 0.814) | **0.839** (0.818 to 0.866) |
| **Hindi test**, accuracy | 0.821 (0.807 to 0.835) | **0.870** (0.857 to 0.882) |
| Hindi test, F1 on the 10 rarest intents | 0.567 | **0.668** |
| Our sentences in Devanagari, accuracy | 0.817 (0.750 to 0.883) | **0.933** (0.883 to 0.975) |
| **Our sentences in Hinglish**, accuracy | 0.267 (0.183 to 0.350) | **0.850** (0.783 to 0.908) |
| CPU time for one sentence with ONNX, p95 | **0.3 ms** | 9.6 ms |
| In a browser on the same laptop, median | **0.2 ms** | 178 ms |

In brackets: where 95% of the scores fall when the test sentences are drawn again at random. macro-F1 is the average over the 59
intents that occur in the test, so a rare intent counts as much as a common one. The 10 rarest have only 74 test sentences together.

Details are in
[the evaluation notebook](https://github.com/bhaveshvinodpatil20/ai-journey/blob/main/05-bhasha-bodh/notebooks/04_evaluation.ipynb).

## Limits and bias

- **It is far too sure of itself.** 99% of its answers come with at least 50%, but only 88% of those are right. "balcony ki batti on
  karo" (switch on the balcony light) becomes `transport_taxi`, with 99%. Don't use the percentage as a warning light.
- **It must choose one of 60 intents,** also when none fits.
- **Hinglish is only tested on 120 sentences,** written by the people who built it. Real people spell in many more ways.
- **`general_quirky`,** the drawer for everything else, gets mixed up with facts, news and the calendar.
- **Rare intents are weak.** It learned `cooking_query` from 4 sentences, and got both of ours wrong.
- **The data is translated from English,** then adapted to India. It is polite, written Hindi, without dialects. Numbers are written
  as words. A few labels are wrong.
- **It is large.** On Hindi alone, counting words with TF-IDF comes within 4 points of accuracy at a thirtieth of the size.

## How to use it

```python
from transformers import pipeline

ask = pipeline(
    "text-classification", "ai-journey-india/bhasha-bodh-muril", revision="v0.1.0", top_k=3
)
for sentence in ("कल सुबह छह बजे अलार्म लगा दो", "kal mausam kaisa rahega"):
    print(sentence, ask(sentence))
```

Write the sentence in lower case and without punctuation, as in the training. `clean` in
[`src/data.py`](https://github.com/bhaveshvinodpatil20/ai-journey/blob/main/05-bhasha-bodh/src/data.py) does that.
