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

# Samvidhan Saathi

Answers questions about the Constitution of India and cites the Article.

Copy this file to `README.md` in the Hub repo `ai-journey-india/samvidhan-saathi`.

## Model

| | |
|---|---|
| Version | TODO (the Hub tag, for example `v0.1.0`) |
| Built by | Raj and Bhavesh Patil |
| Architecture | TODO |
| Size | TODO MB, TODO million parameters |
| Input | a question about the Constitution |
| Output | `{"answer": str, "articles": list[str]}` |

## Intended use

- **Made for:** TODO
- **Not for:** TODO

## Training data

TODO: dataset, link, licence, number of rows, splits, and how it was cleaned.

## Training

TODO: hardware, epochs, batch size, learning rate, fp16 or not, training time.

## Evaluation

| Model | Split | recall@3 for the right Article | CPU latency, p95 |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

## Limits and bias

TODO: who or what is missing from the data, where it fails, and what a wrong answer could cost.

## How to use it

```python
from huggingface_hub import hf_hub_download

weights = hf_hub_download(
    "ai-journey-india/samvidhan-saathi", "model.safetensors", revision="v0.1.0"
)
```
