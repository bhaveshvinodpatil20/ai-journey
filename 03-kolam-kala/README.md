# 03 · Kolam Kala: generating kolam patterns

Draws new kolam patterns in the style of the traditional dot grids.

**Status:** not started · **Demo:** TODO · **Model:** TODO

**Baseline and demo app:** Raj · **Challenger, evaluation and README:** Bhavesh

## Customer brief

Write this first, before any modelling. The first two rows are a draft to argue with.

| | |
|---|---|
| **User persona** | A craft teacher who wants fresh practice patterns every week (draft) |
| **Problem** | Printed pattern books run out and repeat the same designs (draft) |
| **What they do today** | TODO |
| **Constraints** | Hindi first; a low-end Android phone with 2-3 GB of RAM; weak or patchy internet; TODO |
| **Not in scope** | TODO |

## Success criteria

Agree on these numbers **before** building and commit them before the first training run. If a target
changes later, say why in the pull request.

| Criterion | How we measure it | Target |
|---|---|---|
| Quality | FID on held-out patterns, plus a symmetry score | TODO |
| Golden set | mean score in `tests/golden` | TODO (the template starts at 0.80) |
| Speed | p95 latency of `/predict` on a CPU | TODO ms |
| Size | model file on disk | TODO MB |
| Usefulness | people who finish the task without help | TODO of 5 |

## Baseline vs Challenger

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Raj | Bhavesh |
| **Idea** | a convolutional VAE | a DCGAN |
| **Also does** | demo app | evaluation and this README |
| **Notebook** | [baseline.ipynb](notebooks/baseline.ipynb) | [challenger.ipynb](notebooks/challenger.ipynb) |

Both models meet in one shared notebook, [evaluation.ipynb](notebooks/evaluation.ipynb): same test
split, same metric, same machine.

**Stretch goal**, only once everything else is done: Bhavesh trains a small DDPM diffusion model on Colab with Hugging Face Diffusers, and adds it to the evaluation.

Lessons behind it: 09 Autoencoders and VAEs · 10 GANs.

## Data

Write a small generator that draws dot-grid (pulli) kolams. We own the result, so there is no licence question. The few kolam sets on the Hub are tiny or have no clear licence.

| Dataset | Licence | Used for | Rows used |
|---|---|---|---|
| Our own generated kolams | Ours (MIT) | Training and test | TODO |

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
| Quality (FID on held-out patterns, plus a symmetry score) | TODO | TODO |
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
