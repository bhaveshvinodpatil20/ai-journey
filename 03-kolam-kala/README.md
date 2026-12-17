# 03 · Kolam Kala: generating kolam patterns

Draws new kolam patterns in the style of the traditional dot grids.

**Status:** not started · **Demo:** TODO · **Model:** TODO

**Baseline and demo app:** Raj · **Challenger, evaluation and README:** Bhavesh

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
```

How to publish the model and the demo is in [CONTRIBUTING.md](../CONTRIBUTING.md#publishing).

## Results

| | Baseline | Challenger |
|---|---|---|
| Quality (FID on held-out patterns, plus a symmetry score) | TODO | TODO |
| CPU latency, p95 | TODO | TODO |
| Size | TODO | TODO |

**Which one ships, and why:** TODO

## Teach-back

Each of us explains the part the **other** person built, in our own words and without notes. If it
doesn't make sense yet, we go through the code together and write it again.

- **Raj explains the challenger:** TODO
- **Bhavesh explains the baseline:** TODO
- **What surprised us:** TODO
