# 01 · Akshar: handwritten Devanagari characters

Reads a handwritten Devanagari character from a photo.

**Status:** not started · **Demo:** TODO · **Model:** TODO

**Baseline and demo app:** Raj · **Challenger, evaluation and README:** Bhavesh

## Customer brief

Write this first, before any modelling. The first two rows are a draft to argue with.

| | |
|---|---|
| **User persona** | A primary-school teacher checking handwriting practice sheets (draft) |
| **Problem** | Checking every child's letters by hand takes hours each week (draft) |
| **What they do today** | TODO |
| **Constraints** | Hindi first; a low-end Android phone with 2-3 GB of RAM; weak or patchy internet; TODO |
| **Not in scope** | TODO |

## Success criteria

Agree on these numbers **before** building and commit them before the first training run. If a target
changes later, say why in the pull request.

| Criterion | How we measure it | Target |
|---|---|---|
| Quality | macro-F1 over all character classes | TODO |
| Golden set | mean score in `tests/golden` | TODO (the template starts at 0.80) |
| Speed | p95 latency of `/predict` on a CPU | TODO ms |
| Size | model file on disk | TODO MB |
| Usefulness | people who finish the task without help | TODO of 5 |

## Baseline vs Challenger

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Raj | Bhavesh |
| **Idea** | an MLP written from scratch in NumPy: our own forward pass, backpropagation and SGD | a small CNN in PyTorch, with augmentation |
| **Also does** | demo app | evaluation and this README |
| **Notebook** | [baseline.ipynb](notebooks/baseline.ipynb) | [challenger.ipynb](notebooks/challenger.ipynb) |

Both models meet in one shared notebook, [evaluation.ipynb](notebooks/evaluation.ipynb): same test
split, same metric, same machine.

The baseline uses no PyTorch and no autograd, as in lessons 03 and 04. Check the gradients numerically before training.

Lessons behind it: 03 Perceptron · 04 Own framework · 05 Frameworks · 07 ConvNets.

## Data

The UCI set by Shailesh Acharya and Prashnna Gyawali (2015, [doi:10.24432/C5XS53](https://doi.org/10.24432/C5XS53)) has 92,000 grayscale images: 36 consonants and 10 digits, but **no vowels**. Say so in the model card. Download it from UCI: the copies on the Hub are tagged `other` or have no licence. CC BY 4.0 asks us to credit the authors.

| Dataset | Licence | Used for | Rows used |
|---|---|---|---|
| [UCI Devanagari Handwritten Character Dataset](https://archive.ics.uci.edu/dataset/389/devanagari+handwritten+character+dataset) | CC BY 4.0 (on its UCI page, checked 2026-12-16) | Training and test | TODO |

Raw files go in `data/raw/`, which git ignores.

## Run it

From this folder, with the virtual environment active:

```powershell
pip install -e .. -r requirements.txt
pytest                             # fast tests, no weights needed
python app/app.py                  # demo at http://localhost:7860
uvicorn api.main:app --reload      # API docs at http://localhost:8000/docs
```

Docker, Spaces and rollback are in [DEPLOYMENT.md](DEPLOYMENT.md).

## Results

| | Baseline | Challenger |
|---|---|---|
| Quality (macro-F1 over all character classes) | TODO | TODO |
| Golden set score | TODO | TODO |
| CPU latency, p95 | TODO | TODO |
| Size | TODO | TODO |

**Which one ships, and why:** TODO

## Teach-back

Each of us explains the part the **other** person built, in our own words and without notes. If it
doesn't make sense yet, we go through the code together and write it again.

- **Raj explains the challenger:** TODO
- **Bhavesh explains the baseline:** TODO
- **What surprised us:** TODO

## Deployment report

| Criterion | Target | Result | Met? |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

- **Gaps:** TODO
- **Next steps:** TODO

## Customer conversation

How we would explain this to a client who isn't technical, in about two minutes (roughly 250 words).
Cover what it does, how often it gets things wrong, what it must not be used for, and what we need
from them. No jargon.

> TODO
