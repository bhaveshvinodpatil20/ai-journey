---
license: other # TODO: choose one that the dataset and base model licences allow
language:
  - hi
library_name: pytorch
pipeline_tag: question-answering
tags:
  - india
  - ai-journey
# datasets: [TODO]
# base_model: TODO
---

# Kisan Mitra

Ask a farming question aloud in Hindi and hear the answer in Hindi.

Copy this file to `README.md` in the Hub repo `ai-journey-india/kisan-mitra`.

## Model

| | |
|---|---|
| Version | TODO (the Hub tag, for example `v0.1.0`) |
| Built by | Raj and Bhavesh Patil |
| Architecture | TODO |
| Size | TODO MB, TODO million parameters |
| Input | a farming question in Hindi |
| Output | `{"answer": str, "topic": str, "sources": list[str]}` |

## Intended use

- **Made for:** TODO
- **Not for:** TODO

## Training data

TODO: dataset, link, licence, number of rows, splits, and how it was cleaned.

## Training

TODO: hardware, epochs, batch size, learning rate, fp16 or not, training time.

## Evaluation

| Model | Split | share of pilot questions answered correctly | CPU latency, p95 |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

## Limits and bias

TODO: who or what is missing from the data, where it fails, and what a wrong answer could cost.

## How to use it

```python
from huggingface_hub import hf_hub_download

weights = hf_hub_download("ai-journey-india/kisan-mitra", "model.safetensors", revision="v0.1.0")
```
