# 01 · Akshar: handwritten Devanagari characters

> Reads one handwritten Devanagari consonant or digit and shows the three most likely answers, inside the browser.

[![Live demo: Hugging Face Space](https://img.shields.io/badge/Live_demo-Hugging_Face_Space-2ea44f?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/ai-journey-india/akshar)
[![Model: CNN](https://img.shields.io/badge/Model-CNN-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/ai-journey-india/akshar-cnn)
[![Model: MLP in NumPy](https://img.shields.io/badge/Model-MLP_in_NumPy-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/ai-journey-india/akshar-mlp-numpy)
[![CI](https://github.com/bhaveshvinodpatil20/ai-journey/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/bhaveshvinodpatil20/ai-journey/actions/workflows/ci.yml)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-blue)](../LICENSE)
[![Weights: MIT](https://img.shields.io/badge/Weights-MIT-lightgrey)](#data-and-licence)

**▶ [Try the live demo](https://huggingface.co/spaces/ai-journey-india/akshar)** · version `v0.1.0`, published · part of [ai-journey](../README.md)

[![Akshar: a drawn letter bha, read as bha with over 99% confidence](screenshot.png)](https://huggingface.co/spaces/ai-journey-india/akshar)

*The live demo reading a handwritten भ. The example image is from the UCI set (CC BY 4.0).*

## Highlights

- **99.48% accurate on 13,800 test images,** and macro-F1 0.9948 over all 46 classes. That is 72 mistakes, against 663 by the baseline.
- **The baseline is written by hand:** forward pass, backpropagation and SGD in NumPy, with gradients checked numerically. It reaches 95.20%.
- **It says when it is unsure.** Below 95% confidence the demo asks for a check by eye, which catches 59 of the 72 mistakes.

## How it works

```mermaid
flowchart LR
    I["Drawing or photo<br/>of one letter"] --> P["Preprocess<br/>crop, centre, scale"]
    P --> C["CNN, 292,814 weights<br/>1.18 MB"]
    C --> T["Three most likely letters"]
    T --> Q{"At least 95% sure?"}
    Q -->|yes| S["Show the answer"]
    Q -->|no| E["Ask for a check by eye"]
```

<details>
<summary><b>Two models, one evaluation: baseline against challenger</b></summary>

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Raj | Bhavesh |
| **Idea** | an MLP written from scratch in NumPy: our own forward pass, backpropagation and SGD | a small CNN in PyTorch, with augmentation |
| **Notebook** | [01_mlp_from_scratch.ipynb](notebooks/01_mlp_from_scratch.ipynb) | [02_cnn_pytorch.ipynb](notebooks/02_cnn_pytorch.ipynb) |

Both models meet in one shared notebook, [03_evaluation.ipynb](notebooks/03_evaluation.ipynb): same test
split, same metric, same machine.

The baseline uses no PyTorch and no autograd, as in lessons 03 and 04. Its gradients are checked numerically before training.

</details>

<details>
<summary><b>Customer brief</b></summary>

| | |
|---|---|
| **User persona** | A primary-school teacher (classes 1 to 3, about 40 children) who checks Devanagari handwriting practice sheets on their own phone |
| **Problem** | Checking every child's letters by hand takes hours each week, so feedback reaches the child days later |
| **What they do today** | Read each sheet with a red pen and circle the letters that can't be read. This is our assumption: we have not interviewed a teacher yet |
| **Constraints** | Hindi first; a low-end Android phone with 2-3 GB of RAM; weak or patchy internet; no children's names or photos may be stored |
| **Not in scope** | Vowels and matras (the dataset has none), whole words or sentences, giving marks, judging how neat a letter is |

</details>

<details>
<summary><b>Success criteria, agreed before training</b></summary>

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

</details>

## Results

Both models on the same 13,800 test images, measured in
[03_evaluation.ipynb](notebooks/03_evaluation.ipynb) on a laptop CPU (8 cores, 16 threads).

| | Baseline: MLP in NumPy | Challenger: CNN in PyTorch |
|---|---|---|
| Test accuracy | 95.20% | **99.48%** |
| Macro-F1 over all 46 classes | 0.9520 | **0.9948** |
| Mistakes on 13,800 images | 663 | **72** |
| Worst class | ध, 89.3% | ब, 97.3% |
| Most common mix-up | ध read as थ, 14 of 300 | ब read as व, 6 of 300 |
| Golden set score | 0.94 | **1.00** |
| Parameters | 548,398 | **292,814** |
| Size | 2.19 MB | **1.18 MB** |
| CPU latency, p95, with preprocessing | **24.0 ms** | 29.6 ms |

**Which one ships, and why:** the CNN. It makes about nine times fewer mistakes with half the weights.
It is 6 ms slower, which nobody will notice. The MLP has to learn each stroke again for every position;
the CNN slides one small filter over the whole picture.

<details>
<summary><b>Deployment report: the result against each criterion</b></summary>

The criteria are the ones we committed before training. None was changed.

| Criterion | Target | Result | Met? |
|---|---|---|---|
| Baseline quality | at least 90% | 95.20% | yes |
| Challenger quality | at least 98% | 99.48% | yes |
| Shipped quality, macro-F1 | at least 0.98 | 0.9948 | yes |
| Golden set | at least 0.94 | 1.00 | yes |
| Speed, p95 of `/predict` on a CPU | under 200 ms | 32 ms on our laptop | yes |
| Size | at most 5 MB | 1.18 MB | yes |
| Phone | the Space works on a 375 px screen | draw, read and clear work in the live Space on an emulated 375 px screen; not tried on a real phone | yes |
| Usefulness | 4 of 5 people finish without help | not tested with anyone | **no** |

- **Changed on the way:** the public demo is a static page, not a Gradio Space, because Hugging Face now
  asks for a paid plan to host Gradio. The same CNN runs in the visitor's browser: on 2,300 test images it
  gave the same answer as the Python code every time. We gain privacy and lose the feedback button, which
  now exists only in the local Gradio app.
- **Gaps:**
  - We don't know how fast it is on a low-end Android phone. On our laptop the page takes 60 to 90 ms.
  - No teacher has tried it, and the customer brief is still our own guess.
  - It has never been measured on phone photos of children's sheets. The test images are clean scans,
    and the same writers may be in both training and test. Expect a lower score in a classroom.
  - It does not know vowels or matras, but it answers anyway when it sees one.
  - Below 95% confidence the demo asks the teacher to check by eye. On the test split that catches 59 of
    the 72 mistakes; the other 13 look certain and are wrong.
  - The golden labels still need a check by both of us.
- **Found while testing the demo:** the sketchpad opened without a brush, so the first stroke did
  nothing, and again after Clear. Gradio also kept every picture in a temporary folder. Both are fixed.
  The browser version cut 12 of 2,300 letters one pixel differently until we compared it with Python.
- **Next steps:** try it on a cheap Android phone; watch five people use it, a teacher among them;
  collect about 200 phone photos, with consent, as a second test set; then add the vowels.

</details>

## Limitations

- **Clean scans only.** It has never been measured on phone photos of children's sheets. Expect a lower score in a classroom.
- **The same writers may be in both training and test:** the dataset does not say who wrote which image.
- **No vowels, matras or words.** It answers anyway when it sees one.
- **13 of the 72 mistakes look certain** and are wrong, so it must not be used to give marks.
- **No teacher has tried it,** and we don't know how fast it is on a low-end Android phone.

## Lessons learned

<details>
<summary><b>What we did not expect</b></summary>

- The gradient check first reported a gap of 0.06 although the gradients were right. One nudge had pushed
  a hidden unit across the corner of ReLU, where the slope is not defined. The check now skips those.
- Some of the CNN's "mistakes" look like wrong labels in the dataset: three त्र images look like ब.

</details>

## Data and licence

The UCI set by Shailesh Acharya and Prashnna Gyawali (2015, [doi:10.24432/C5XS53](https://doi.org/10.24432/C5XS53)) has 92,000 grayscale images: 36 consonants and 10 digits, but **no vowels**. Say so in the model card. Download it from UCI: the copies on the Hub are tagged `other` or have no licence. CC BY 4.0 asks us to credit the authors.

| Dataset | Licence | Used for | Rows used |
|---|---|---|---|
| [UCI Devanagari Handwritten Character Dataset](https://archive.ics.uci.edu/dataset/389/devanagari+handwritten+character+dataset) | CC BY 4.0 (on its UCI page, checked 2026-12-16) | Training and test | 91,987 of 92,000 |

<details>
<summary><b>How we prepared and checked the data</b></summary>

`python -m src.data` downloads the images to `data/raw/`, which git ignores. The split is fixed and
committed in [`data/splits.csv.gz`](data/splits.csv.gz), so both models see exactly the same images:

| Split | Images | Per class | Where it comes from |
|---|---|---|---|
| Train | 68,987 | 1,487 to 1,500 | the authors' training set |
| Validation | 9,200 | 200 | drawn from the authors' training set, class by class, seed 42 |
| Test | 13,800 | 300 | the authors' own test set, untouched |
| Left out | 13 | 0 to 13 | training images that are exact copies of a validation or test image |

The set does not say who wrote which image, so the same person may appear in both training and test.

</details>

The code is under the [MIT License](../LICENSE). The published weights are under MIT.

## Run locally

From this folder, with the virtual environment active:

```powershell
pip install -e .. -r requirements.txt
python -m src.data                 # download the dataset (80 MB), only needed for the notebooks
pytest                             # fast tests, no weights needed
$env:MODEL_REPO = "ai-journey-india/akshar-cnn"
$env:MODEL_VERSION = "v0.1.0"
python app/app.py                  # Gradio app at http://localhost:7860
uvicorn api.main:app --reload      # API docs at http://localhost:8000/docs
```

<details>
<summary><b>More on running it and publishing a new version</b></summary>

The public demo is the static page in [`web/`](web). It runs the same CNN inside the browser. Docker, the
Space and rollback are in [DEPLOYMENT.md](DEPLOYMENT.md).

</details>

## Project structure

```text
01-akshar/
├── api/                      # FastAPI service and Dockerfile
├── app/                      # the same demo as a local Gradio app
├── data/                     # splits, labels and small tables
├── notebooks/                # baseline, challenger and shared evaluation
├── src/                      # model code shared by the notebooks and the app
├── tests/                    # fast tests
├── web/                      # the public demo, a static page
├── DEPLOYMENT.md             # API, Docker, Space and rollback
├── MODEL_CARD.md             # model card on the Hub
├── MODEL_CARD_MLP.md         # model card on the Hub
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

- **Dataset:** UCI Devanagari Handwritten Character Dataset by Shailesh Acharya and Prashnna Gyawali (2015), CC BY 4.0.
- **Curriculum:** Microsoft's [AI-For-Beginners](https://github.com/microsoft/AI-For-Beginners) (MIT). Lessons behind this project: 03 Perceptron · 04 Own framework · 05 Frameworks · 07 ConvNets.
