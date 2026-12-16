# 04 · Sadak Suraksha: potholes and road hazards

Finds potholes and other hazards in road photos.

**Status:** not started · **Demo:** TODO · **Model:** TODO

**Baseline and demo app:** Bhavesh · **Challenger, evaluation and README:** Raj

## Customer brief

Write this first, before any modelling. The first two rows are a draft to argue with.

| | |
|---|---|
| **User persona** | A ward engineer who plans road repairs (draft) |
| **Problem** | Complaints arrive without a location or a photo, so repairs are planned by guesswork (draft) |
| **What they do today** | TODO |
| **Constraints** | Hindi first; a low-end Android phone with 2-3 GB of RAM; weak or patchy internet; TODO |
| **Not in scope** | TODO |

## Success criteria

Agree on these numbers **before** building and commit them before the first training run. If a target
changes later, say why in the pull request.

| Criterion | How we measure it | Target |
|---|---|---|
| Quality | mAP@50 on Indian road photos the models have not seen | TODO |
| Golden set | mean score in `tests/golden` | TODO (the template starts at 0.80) |
| Speed | p95 latency of `/predict` on a CPU | TODO ms |
| Size | model file on disk | TODO MB |
| Usefulness | people who finish the task without help | TODO of 5 |

## Baseline vs Challenger

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Bhavesh | Raj |
| **Idea** | SSDLite with a MobileNetV3 backbone | RT-DETRv2 with an R18 backbone |
| **Also does** | demo app | evaluation and this README |
| **Notebook** | [baseline.ipynb](notebooks/baseline.ipynb) | [challenger.ipynb](notebooks/challenger.ipynb) |

Both models meet in one shared notebook, [evaluation.ipynb](notebooks/evaluation.ipynb): same test
split, same metric, same machine.

Both detectors have permissive licences. [ADR 0001](../docs/adr/0001-detectors-with-permissive-licences.md) explains why that ruled out the popular YOLO package.

RT-DETRv2 may not train in 4 GB. Try a small batch with gradient accumulation first, and move to Colab if it doesn't fit.

**Segmentation (lesson 12) is skipped:** the dataset has boxes but no masks.

Lessons behind it: 06 Intro to computer vision · 11 Object detection.

## Data

RDD2022 has road photos from six countries, taken mostly from vehicles, with boxes for potholes and three kinds of crack. The Hub copy has a `country` field: report the score on the Indian photos first. It is an unofficial copy of the [original](https://github.com/sekilab/RoadDamageDetector), whose authors state the same licence. Cite their paper, [arXiv:2209.08538](https://arxiv.org/abs/2209.08538).

| Dataset | Licence | Used for | Rows used |
|---|---|---|---|
| [dronefreak/RDD2022](https://huggingface.co/datasets/dronefreak/RDD2022) | CC BY-SA 4.0, share-alike (checked 2026-12-16) | Training and test | TODO |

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
| Quality (mAP@50 on Indian road photos the models have not seen) | TODO | TODO |
| Golden set score | TODO | TODO |
| CPU latency, p95 | TODO | TODO |
| Size | TODO | TODO |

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
