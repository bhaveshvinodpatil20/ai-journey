# 05 · Bhasha Bodh: what a Hindi sentence asks for

Works out what a Hindi sentence is asking for.

**Status:** not started · **Demo:** TODO · **Model:** TODO

**Baseline and demo app:** Raj · **Challenger, evaluation and README:** Bhavesh

## Baseline vs Challenger

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Raj | Bhavesh |
| **Idea** | three steps: TF-IDF with logistic regression, then word embeddings with a plot of the vectors, then a small GRU | MuRIL fine-tuned for intent classification |
| **Also does** | demo app | evaluation and this README |
| **Notebook** | [baseline.ipynb](notebooks/baseline.ipynb) | [challenger.ipynb](notebooks/challenger.ipynb) |

Both models meet in one shared notebook, [evaluation.ipynb](notebooks/evaluation.ipynb): same test
split, same metric, same machine.

Lessons behind it: 13 Text representation · 14 Embeddings · 16 RNNs · 18 Transformers.

## Data

Use the `hi-IN` part of MASSIVE. The same intent classifier will route questions in the capstone, so keep its API stable.

| Dataset | Licence | Used for | Rows used |
|---|---|---|---|
| [AmazonScience/massive](https://huggingface.co/datasets/AmazonScience/massive) | CC BY 4.0 (checked 2026-12-16) | Training and test | TODO |

Raw files go in `data/raw/`, which git ignores.

## Run it

From this folder, with the virtual environment active:

```powershell
pip install -e .. -r requirements.txt
pytest                             # fast tests, no weights needed
python app/app.py                  # demo at http://localhost:7860
```

How to publish the model and the demo is in [CONTRIBUTING.md](../CONTRIBUTING.md#publishing).

## Results

| | Baseline | Challenger |
|---|---|---|
| Quality (macro-F1 over the intent classes) | TODO | TODO |
| CPU latency, p95 | TODO | TODO |
| Size | TODO | TODO |

**Which one ships, and why:** TODO

## Teach-back

Each of us explains the part the **other** person built, in our own words and without notes. If it
doesn't make sense yet, we go through the code together and write it again.

- **Raj explains the challenger:** TODO
- **Bhavesh explains the baseline:** TODO
- **What surprised us:** TODO
