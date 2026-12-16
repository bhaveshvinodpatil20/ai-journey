---
license: other # TODO: choose one that the dataset and base model licences allow
language:
  - hi
library_name: pytorch
pipeline_tag: unconditional-image-generation
tags:
  - india
  - ai-journey
# datasets: [TODO]
# base_model: TODO
---

# Kolam Kala

Draws new kolam patterns in the style of the traditional dot grids.

Copy this file to `README.md` in the Hub repo `ai-journey-india/kolam-kala`.

## Model

| | |
|---|---|
| Version | TODO (the Hub tag, for example `v0.1.0`) |
| Built by | Raj and Bhavesh Patil |
| Architecture | TODO |
| Size | TODO MB, TODO million parameters |
| Input | grid and seed, for example 7x7:42 |
| Output | `{"image_png_base64": str, "properties": list[str]}` |

## Intended use

- **Made for:** TODO
- **Not for:** TODO

## Training data

TODO: dataset, link, licence, number of rows, splits, and how it was cleaned.

## Training

TODO: hardware, epochs, batch size, learning rate, fp16 or not, training time.

## Evaluation

| Model | Split | FID on held-out patterns | CPU latency, p95 |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

## Limits and bias

TODO: who or what is missing from the data, where it fails, and what a wrong answer could cost.

## How to use it

```python
from huggingface_hub import hf_hub_download

weights = hf_hub_download("ai-journey-india/kolam-kala", "model.safetensors", revision="v0.1.0")
```
