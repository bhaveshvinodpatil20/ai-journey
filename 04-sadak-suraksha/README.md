# 04 · Sadak Suraksha: potholes and road hazards

Finds potholes and other hazards in road photos.

**Status:** not started · **Demo:** TODO · **Model:** TODO

**Baseline and demo app:** Bhavesh · **Challenger, evaluation and README:** Raj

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
```

How to publish the model and the demo is in [CONTRIBUTING.md](../CONTRIBUTING.md#publishing).

## Results

| | Baseline | Challenger |
|---|---|---|
| Quality (mAP@50 on Indian road photos the models have not seen) | TODO | TODO |
| CPU latency, p95 | TODO | TODO |
| Size | TODO | TODO |

**Which one ships, and why:** TODO

## Teach-back

Each of us explains the part the **other** person built, in our own words and without notes. If it
doesn't make sense yet, we go through the code together and write it again.

- **Raj explains the baseline:** TODO
- **Bhavesh explains the challenger:** TODO
- **What surprised us:** TODO
