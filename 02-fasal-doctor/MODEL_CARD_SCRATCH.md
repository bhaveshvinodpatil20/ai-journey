---
license: cc-by-sa-3.0
language:
  - en
  - hi
library_name: pytorch
pipeline_tag: image-classification
datasets:
  - mohanty/PlantVillage
tags:
  - agriculture
  - plant-disease
  - india
  - ai-journey
metrics:
  - accuracy
  - f1
model-index:
  - name: fasal-doctor-scratch-cnn
    results:
      - task:
          type: image-classification
          name: Image classification
        dataset:
          name: "PlantVillage, 19 classes, held-out leaves (lab)"
          type: mohanty/PlantVillage
          split: test
        metrics:
          - type: "accuracy"
            value: 0.9615
            name: "Accuracy"
          - type: "f1"
            value: 0.951
            name: "Macro-F1"
      - task:
          type: image-classification
          name: Image classification
        dataset:
          name: "PlantDoc, 15 shared classes (photos from real fields)"
          type: plantdoc
          split: test
        metrics:
          - type: "accuracy"
            value: 0.175
            name: "Accuracy"
          - type: "f1"
            value: 0.145
            name: "Macro-F1"
---

# Fasal Doctor: CNN from scratch

A small convolutional network that names the most likely disease on **one leaf** of corn, bell pepper, potato or
tomato. It started from random weights and has only ever seen PlantVillage photos.

It is the baseline of our project. The model that ships in the
[demo](https://huggingface.co/spaces/ai-journey-india/fasal-doctor) is
[fasal-doctor-efficientnet-b0](https://huggingface.co/ai-journey-india/fasal-doctor-efficientnet-b0).

> **Not a substitute for an agronomist.** It is right on 96.2% of lab photos, but on only **17.5% of photos from
> real fields**. Confirm with your local Krishi Vigyan Kendra before you spray or pull out anything.

## Model

| | |
|---|---|
| Version | `v0.1.0` |
| Built by | [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) |
| Architecture | Four blocks of two 3x3 convolutions (32, 64, 128, 256 filters) with batch norm and ReLU, then average pooling, dropout and one linear layer |
| Size | 4.7 MB, 1,178,099 parameters |
| Input | One RGB photo, 128 x 128, values from 0 to 1 |
| Output | 19 scores: four crops, healthy or with one of their diseases |

The weights are in `model.safetensors`. Its metadata holds the class names, in order.

## Intended use

- **Made for:** learning how a CNN works, and as a baseline to compare with.
- **Not for:** deciding what to spray or which plants to pull out, or any decision about a farmer.

## Data and licences

Training and lab test: [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) by Mohanty, Hughes and
Salathé (2016), [doi:10.3389/fpls.2016.01419](https://doi.org/10.3389/fpls.2016.01419), **CC BY-SA 3.0**. Field test
only: [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) by Singh and others (2020),
[doi:10.1145/3371158.3371196](https://doi.org/10.1145/3371158.3371196), CC BY 4.0.

**Share-alike:** PlantVillage asks that work built on it is shared under the same terms, so these weights are
**CC BY-SA 3.0** too. If you build on them, credit the dataset and keep the licence.

17,576 training, 4,104 validation and 4,235 test photos. Photos of one leaf never appear in two splits, as far as
the authors' list of leaves and the camera numbers tell us. 724 photos too close to a held-out one were left out.

## Training

One RTX 3050 Ti laptop GPU (4 GB), fp16, batch size 64, AdamW with a one-cycle learning rate (2e-3 at its peak),
about 3.5 minutes. Ten epochs at most; the ninth had the best macro-F1 on validation and was kept. Flips, turns up
to 30 degrees, zoom, brightness, contrast and saturation. Rare classes weigh more in the loss.

## Evaluation

| Model | Lab accuracy | Lab macro-F1 | Field accuracy | Field macro-F1 | CPU latency, p95 |
|---|---|---|---|---|---|
| **Scratch CNN** | 96.15% | 0.951 | 17.5% | 0.145 | **17 ms** |
| EfficientNet-B0 | **98.63%** | **0.984** | **28.8%** | **0.253** | 26 ms |

Lab: 4,235 PlantVillage photos, 19 classes. Field: 1,380 PlantDoc photos, the 15 classes both sets have.

## Limits and bias

- **The lab-to-field gap is huge.** Always naming the most common field class would give 13.3%, and this model
  gets 17.5%. In the field it is barely better than guessing.
- **It needs the background.** When we paint the table around the leaf grey, its accuracy on lab photos falls from
  96% to 60%.
- **Only four crops and 19 conditions.** Shown any other plant, or no leaf at all, it still names one of them.
- **Four classes were never tested in the field:** healthy corn, healthy potato, spider mites and target spot.

## How to use it

From a copy of [our repository](https://github.com/bhaveshvinodpatil20/ai-journey), in the `02-fasal-doctor`
folder:

```python
from pathlib import Path

from src.predictor import Predictor
from src.settings import Settings

predictor = Predictor(
    Settings(model_repo="ai-journey-india/fasal-doctor-scratch-cnn", model_version="v0.1.0")
)
predictor.load()
answer = predictor.predict(Path("app/examples/4-tomato.jpg").read_bytes())
print(answer["en"], answer["hi"], answer["confidence"])
```
