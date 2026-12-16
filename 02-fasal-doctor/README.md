# 02 · Fasal Doctor: crop disease from a leaf photo

Spots crop disease from a phone photo of a leaf.

**Status:** not started · **Demo:** TODO · **Model:** TODO

**Baseline and demo app:** Bhavesh · **Challenger, evaluation and README:** Raj

## Customer brief

Write this first, before any modelling. The first two rows are a draft to argue with.

| | |
|---|---|
| **User persona** | A smallholder farmer with a low-end Android phone (draft) |
| **Problem** | By the time an expert visits, the disease has spread across the field (draft) |
| **What they do today** | TODO |
| **Constraints** | Hindi first; a low-end Android phone with 2-3 GB of RAM; weak or patchy internet; TODO |
| **Not in scope** | TODO |

## Success criteria

Agree on these numbers **before** building and commit them before the first training run. If a target
changes later, say why in the pull request.

| Criterion | How we measure it | Target |
|---|---|---|
| Quality | macro-F1 on lab photos and on field photos, reported separately | TODO |
| Lab-to-field gap | lab macro-F1 minus field macro-F1, on the shared classes | TODO |
| Golden set | mean score in `tests/golden` | TODO (the template starts at 0.80) |
| Speed | p95 latency of `/predict` on a CPU | TODO ms |
| Size | model file on disk | TODO MB |
| Usefulness | people who finish the task without help | TODO of 5 |

## Baseline vs Challenger

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Bhavesh | Raj |
| **Idea** | a small CNN trained from scratch | EfficientNet-B0 fine-tuned end to end, with Grad-CAM to show what it looks at |
| **Also does** | demo app | evaluation and this README |
| **Notebook** | [baseline.ipynb](notebooks/baseline.ipynb) | [challenger.ipynb](notebooks/challenger.ipynb) |

Both models meet in one shared notebook, [evaluation.ipynb](notebooks/evaluation.ipynb): same test
split, same metric, same machine.

A frozen MobileNetV3 with a new classifier is an extra row in the results, for comparison only. It does not compete to ship. Raj runs it in the evaluation notebook.

Lessons behind it: 07 ConvNets · 08 Transfer learning.

## Data

Train on PlantVillage, where every leaf was photographed on a plain background. Test on PlantDoc too, which has real-world photos. Score only the classes that both sets share, and **never train on PlantDoc**: the drop from lab to field is the main thing we want to tell the customer. PlantDoc's photos were collected from the internet, so link to the set and don't upload copies of its images.

| Dataset | Licence | Used for | Rows used |
|---|---|---|---|
| [mohanty/PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) | CC BY-SA 3.0, share-alike (checked 2026-12-16) | Training and lab test | TODO |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) | CC BY 4.0 (in its own repo, checked 2026-12-16) | Field test only | TODO |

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

| | Baseline: CNN from scratch | Challenger: EfficientNet-B0 | Comparison only: frozen MobileNetV3 |
|---|---|---|---|
| Macro-F1, lab photos | TODO | TODO | TODO |
| Macro-F1, field photos | TODO | TODO | TODO |
| **Lab-to-field gap** | TODO | TODO | TODO |
| Golden set score | TODO | TODO | TODO |
| CPU latency, p95 | TODO | TODO | TODO |
| Size | TODO | TODO | TODO |

**What the gap means for the farmer:** TODO

**Which one ships, and why:** TODO

## Teach-back

Each of us explains the part the **other** person built, in our own words and without notes. If it
doesn't make sense yet, we go through the code together and write it again.

- **Raj explains the baseline:** TODO
- **Bhavesh explains the challenger:** TODO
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
