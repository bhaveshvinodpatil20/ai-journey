---
license: other # TODO: choose one that the dataset and base model licences allow
language:
  - hi
library_name: pytorch
pipeline_tag: image-classification
tags:
  - india
  - ai-journey
# datasets: [TODO]
# base_model: TODO
---

# Akshar

Reads a handwritten Devanagari character from a photo.

Copy this file to `README.md` in the Hub repo `ai-journey-india/akshar`.

## Model

| | |
|---|---|
| Version | TODO (the Hub tag, for example `v0.1.0`) |
| Built by | Raj and Bhavesh Patil |
| Architecture | TODO |
| Size | TODO MB, TODO million parameters |
| Input | the raw bytes of one image file |
| Output | `{"label": str, "confidence": float}` |

## Intended use

- **Made for:** TODO
- **Not for:** TODO

## Training data

UCI Devanagari Handwritten Character Dataset, Acharya and Gyawali, 2015, CC BY 4.0. It has no vowels.

TODO: number of rows, splits, and how it was cleaned.

## Training

TODO: hardware, epochs, batch size, learning rate, fp16 or not, training time.

## Evaluation

| Model | Split | macro-F1 over all character classes | CPU latency, p95 |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

## Limits and bias

TODO: who or what is missing from the data, where it fails, and what a wrong answer could cost.

## How to use it

```python
from huggingface_hub import hf_hub_download

weights = hf_hub_download("ai-journey-india/akshar", "model.safetensors", revision="v0.1.0")
```
