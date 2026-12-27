---
license: mit
language:
  - hi
library_name: pytorch
pipeline_tag: text-classification
datasets:
  - AmazonScience/massive
tags:
  - intent-classification
  - gru
  - word2vec
  - onnx
  - hindi
  - india
  - ai-journey
metrics:
  - accuracy
  - f1
model-index:
  - name: bhasha-bodh-gru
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
            value: 0.821
            name: "Accuracy"
          - type: "f1"
            value: 0.784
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
            value: 0.267
            name: "Accuracy"
          - type: "f1"
            value: 0.253
            name: "Macro-F1"
---

# Bhasha Bodh: bi-GRU

Works out what a Hindi sentence asks for: an alarm, the weather, a song, or one of 57 other things. 1 MB, so it runs on any
phone. This is the baseline of
[Bhasha Bodh](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/05-bhasha-bodh) and the first choice in the
[demo](https://huggingface.co/spaces/ai-journey-india/bhasha-bodh).

> **Devanagari only.** On the same requests in Latin letters ("kal subah alarm laga do") it is right in only 27% of cases,
> because it doesn't know the words. Use [MuRIL](https://huggingface.co/ai-journey-india/bhasha-bodh-muril) for Hinglish.

## Model

| | |
|---|---|
| Version | `v0.1.0` |
| Built by | [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) |
| Architecture | 3,162 word vectors with 100 numbers each, started from our own word2vec → a GRU in both directions, 128 numbers each → the largest value of each number → 60 scores |
| Size | 508,260 parameters. `model.safetensors` 2.0 MB, `model.onnx` 1.0 MB with 16-bit weights |
| Input | The numbers of the words in one sentence, from `vocab.json`. 1 stands for every unknown word |
| Output | 60 scores, in the order of the [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) intents |

## Intended use

- **Made for:** learning how word embeddings and recurrent networks work, and a quick guess on a phone without internet.
- **Not for:** anything where a wrong guess costs money, time or safety, romanised Hindi, or questions outside the 60 intents. It
  has no answer for "none of these".

## Training data

The Hindi part (`hi-IN`) of [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) by FitzGerald and others at Amazon
(2022), [arXiv:2204.08582](https://arxiv.org/abs/2204.08582), CC BY 4.0. The official split: 11,514 sentences for training, 2,033 to
choose the settings, 2,974 for the test. We put every sentence into one spelling (Unicode NFC, lower case, no punctuation).

## Training

One RTX 3050 Ti laptop GPU (4 GB), fp16. word2vec: skip-gram with ten random words for each real pair, 30 rounds. GRU: 20 epochs,
batch size 64, AdamW with a one-cycle learning rate (2e-3 at its peak), label smoothing 0.1, dropout 0.5, a tenth of the words
hidden. Together about a minute. We kept the epoch with the best macro-F1 on the dev sentences.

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

- **It can't read Hinglish.** 79% of the words in our Hinglish sentences are unknown to it. What it gets right it owes to English
  words such as "email" and "podcast".
- **It only knows 3,160 words.** A new word, a new spelling or a typing mistake becomes "unknown". In the dev sentences that is 6%
  of the words.
- **It must choose one of 60 intents,** also when none fits.
- **Rare intents are weak.** It learned `cooking_query` from 4 sentences, and `general_greet` from 25.
- **Counting words is just as good on Hindi:** TF-IDF with logistic regression has a macro-F1 of 0.787.
- **The data is translated from English,** then adapted to India. It is polite, written Hindi, without dialects. Numbers are written
  as words. A few labels are wrong, and it has learned some of those too.

## How to use it

From a copy of [our repository](https://github.com/bhaveshvinodpatil20/ai-journey), in the `05-bhasha-bodh` folder:

```python
from huggingface_hub import hf_hub_download

from src.baselines import load_gru, predict_gru
from src.labels import KEYS

files = [
    hf_hub_download("ai-journey-india/bhasha-bodh-gru", file, revision="v0.1.0")
    for file in ("model.safetensors", "vocab.json")
]
model, vocabulary = load_gru(*files)
scores = predict_gru(model, vocabulary, ["कल सुबह छह बजे अलार्म लगा दो"])[0]
for i in scores.argsort()[::-1][:3]:
    print(KEYS[i], f"{scores[i]:.0%}")
```
