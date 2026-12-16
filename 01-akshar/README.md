# 01 · Akshar: handwritten Devanagari characters

Reads a handwritten Devanagari character from a photo.

**Status:** in progress · **Demo:** TODO · **Model:** TODO

**Baseline and demo app:** Raj · **Challenger, evaluation and README:** Bhavesh

## Customer brief

| | |
|---|---|
| **User persona** | A primary-school teacher (classes 1 to 3, about 40 children) who checks Devanagari handwriting practice sheets on their own phone |
| **Problem** | Checking every child's letters by hand takes hours each week, so feedback reaches the child days later |
| **What they do today** | Read each sheet with a red pen and circle the letters that can't be read. This is our assumption: we have not interviewed a teacher yet |
| **Constraints** | Hindi first; a low-end Android phone with 2-3 GB of RAM; weak or patchy internet; no children's names or photos may be stored |
| **Not in scope** | Vowels and matras (the dataset has none), whole words or sentences, giving marks, judging how neat a letter is |

## Success criteria

Agreed and committed **before** the first training run. If a target changes later, we say why in the
pull request.

| Criterion | How we measure it | Target |
|---|---|---|
| Baseline quality | accuracy of the NumPy MLP on the test split | at least 90% |
| Challenger quality | accuracy of the CNN on the test split | at least 98% |
| Shipped quality | macro-F1 over all 46 classes, test split | at least 0.98 |
| Golden set | mean score in `tests/golden` (50 images) | at least 0.94 |
| Speed | p95 latency of `/predict` on a CPU, one image | under 200 ms |
| Size | model file on disk | at most 5 MB |
| Phone | draw a letter in the Space on a phone-sized screen (375 px) and read the top 3 | works |
| Usefulness | people who finish the task without help | 4 of 5 |

## Baseline vs Challenger

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Raj | Bhavesh |
| **Idea** | an MLP written from scratch in NumPy: our own forward pass, backpropagation and SGD | a small CNN in PyTorch, with augmentation |
| **Also does** | demo app | evaluation and this README |
| **Notebook** | [01_mlp_from_scratch.ipynb](notebooks/01_mlp_from_scratch.ipynb) | [02_cnn_pytorch.ipynb](notebooks/02_cnn_pytorch.ipynb) |

Both models meet in one shared notebook, [03_evaluation.ipynb](notebooks/03_evaluation.ipynb): same test
split, same metric, same machine.

The baseline uses no PyTorch and no autograd, as in lessons 03 and 04. Check the gradients numerically before training.

Lessons behind it: 03 Perceptron · 04 Own framework · 05 Frameworks · 07 ConvNets.

## Data

The UCI set by Shailesh Acharya and Prashnna Gyawali (2015, [doi:10.24432/C5XS53](https://doi.org/10.24432/C5XS53)) has 92,000 grayscale images: 36 consonants and 10 digits, but **no vowels**. Say so in the model card. Download it from UCI: the copies on the Hub are tagged `other` or have no licence. CC BY 4.0 asks us to credit the authors.

| Dataset | Licence | Used for | Rows used |
|---|---|---|---|
| [UCI Devanagari Handwritten Character Dataset](https://archive.ics.uci.edu/dataset/389/devanagari+handwritten+character+dataset) | CC BY 4.0 (on its UCI page, checked 2026-12-16) | Training and test | 91,987 of 92,000 |

`python -m src.data` downloads the images to `data/raw/`, which git ignores. The split is fixed and
committed in [`data/splits.csv.gz`](data/splits.csv.gz), so both models see exactly the same images:

| Split | Images | Per class | Where it comes from |
|---|---|---|---|
| Train | 68,987 | 1,487 to 1,500 | the authors' training set |
| Validation | 9,200 | 200 | drawn from the authors' training set, class by class, seed 42 |
| Test | 13,800 | 300 | the authors' own test set, untouched |
| Left out | 13 | 0 to 13 | training images that are exact copies of a validation or test image |

The set does not say who wrote which image, so the same person may appear in both training and test.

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
