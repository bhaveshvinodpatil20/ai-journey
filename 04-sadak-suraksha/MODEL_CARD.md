---
license: other # TODO: choose one that the dataset and base model licences allow
language:
  - hi
library_name: pytorch
pipeline_tag: object-detection
tags:
  - india
  - ai-journey
# datasets: [TODO]
# base_model: TODO
---

# Sadak Suraksha

Finds potholes and other hazards in road photos.

Copy this file to `README.md` in the Hub repo `ai-journey-india/sadak-suraksha`.

## Model

| | |
|---|---|
| Version | TODO (the Hub tag, for example `v0.1.0`) |
| Built by | Raj and Bhavesh Patil |
| Architecture | TODO |
| Size | TODO MB, TODO million parameters |
| Input | the raw bytes of one image file |
| Output | `{"boxes": [{"label": str, "score": float, "xyxy": [x1, y1, x2, y2]}]}` |

## Intended use

- **Made for:** TODO
- **Not for:** TODO

## Training data

TODO: dataset, link, licence, number of rows, splits, and how it was cleaned.

## Training

TODO: hardware, epochs, batch size, learning rate, fp16 or not, training time.

## Evaluation

| Model | Split | mAP@50 on the held-out test split | CPU latency, p95 |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

## Limits and bias

TODO: who or what is missing from the data, where it fails, and what a wrong answer could cost.

## How to use it

```python
from huggingface_hub import hf_hub_download

weights = hf_hub_download("ai-journey-india/sadak-suraksha", "model.safetensors", revision="v0.1.0")
```
