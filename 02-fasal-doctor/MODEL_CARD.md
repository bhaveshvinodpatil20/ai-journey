---
license: cc-by-sa-3.0 # same as PlantVillage, which is share-alike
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

# Fasal Doctor

Spots crop disease from a phone photo of a leaf.

Copy this file to `README.md` in the Hub repo `ai-journey-india/fasal-doctor`.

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

PlantVillage, **CC BY-SA 3.0**. This licence is share-alike, so we credit the dataset and release these weights under the same licence. PlantDoc (CC BY 4.0) was used for testing only.

TODO: number of rows, splits, and how it was cleaned.

## Training

TODO: hardware, epochs, batch size, learning rate, fp16 or not, training time.

## Evaluation

| Model | Split | macro-F1 on lab photos and on field photos | CPU latency, p95 |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

## Limits and bias

TODO: who or what is missing from the data, where it fails, and what a wrong answer could cost.

## How to use it

```python
from huggingface_hub import hf_hub_download

weights = hf_hub_download("ai-journey-india/fasal-doctor", "model.safetensors", revision="v0.1.0")
```
