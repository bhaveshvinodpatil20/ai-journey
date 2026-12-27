---
license: cc-by-sa-3.0
language:
  - en
  - hi
library_name: pytorch
pipeline_tag: image-classification
base_model: timm/efficientnet_b0.ra_in1k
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
  - name: fasal-doctor-efficientnet-b0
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
            value: 0.9863
            name: "Accuracy"
          - type: "f1"
            value: 0.984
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
            value: 0.288
            name: "Accuracy"
          - type: "f1"
            value: 0.253
            name: "Macro-F1"
---

# Fasal Doctor: EfficientNet-B0

Names the most likely disease on **one leaf** of corn, bell pepper, potato or tomato. This is the model behind
the [Fasal Doctor demo](https://huggingface.co/spaces/ai-journey-india/fasal-doctor).

> **Not a substitute for an agronomist.** It is right on 98.6% of lab photos, but on only **28.8% of photos from
> real fields**. Confirm with your local Krishi Vigyan Kendra before you spray or pull out anything.

## Model

| | |
|---|---|
| Version | `v0.1.0` |
| Built by | [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) |
| Architecture | EfficientNet-B0 from torchvision, with one new linear layer |
| Size | 16.3 MB, 4,031,887 parameters |
| Input | One RGB photo, 224 x 224, values from 0 to 1 (the model normalises them itself) |
| Output | 19 scores |

`model.safetensors` holds the weights, and its metadata the class names in order. `model.onnx` (8.2 MB) is the
same model for the browser, with its weights stored in 16 bits. It also returns a Grad-CAM heatmap for every
class.

**Classes.** Corn: gray leaf spot, common rust, northern leaf blight, healthy. Bell pepper: bacterial spot,
healthy. Potato: early blight, late blight, healthy. Tomato: bacterial spot, early blight, late blight, leaf
mold, septoria leaf spot, two-spotted spider mites, target spot, yellow leaf curl virus, mosaic virus, healthy.

## Intended use

- **Made for:** learning how transfer learning and Grad-CAM work, and showing how far a lab score can be from
  real life.
- **Not for:** deciding what to spray, how much, or which plants to pull out. Not for insurance, loans or any
  other decision about a farmer.

## Data and licences

| | Source | Licence |
|---|---|---|
| Training and lab test | [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) by Mohanty, Hughes and Salathé (2016), [doi:10.3389/fpls.2016.01419](https://doi.org/10.3389/fpls.2016.01419) | CC BY-SA 3.0 |
| Field test only | [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) by Singh and others (2020), [doi:10.1145/3371158.3371196](https://doi.org/10.1145/3371158.3371196) | CC BY 4.0 |
| Starting weights | torchvision `EfficientNet_B0_Weights.IMAGENET1K_V1`, trained on ImageNet | Apache-2.0 ([timm](https://huggingface.co/timm/efficientnet_b0.ra_in1k), where torchvision took them from) |

**Share-alike:** PlantVillage asks that work built on it is shared under the same terms, so these weights are
**CC BY-SA 3.0**. If you build on them, credit the dataset and keep the licence. ImageNet has its own terms for its
images, so check them if you plan a commercial use.

17,576 training, 4,104 validation and 4,235 test photos. Photos of one leaf never appear in two splits, as far as
the authors' list of leaves and the camera numbers tell us. 724 photos too close to a held-out one were left out.

## Training

One RTX 3050 Ti laptop GPU (4 GB), fp16, batch size 32, AdamW with a one-cycle learning rate, about 3 minutes. Two
epochs for the new layer alone (2e-3 at its peak), then five epochs for the last three blocks too (4e-4). Flips,
turns up to 30 degrees, zoom, brightness, contrast and saturation. Rare classes weigh more in the loss.

## Evaluation

| Model | Lab accuracy | Lab macro-F1 | Field accuracy | Field macro-F1 | CPU latency, p95 |
|---|---|---|---|---|---|
| **EfficientNet-B0** | **98.63%** | **0.984** | **28.8%** | **0.253** | 26 ms |
| [Scratch CNN](https://huggingface.co/ai-journey-india/fasal-doctor-scratch-cnn) | 96.15% | 0.951 | 17.5% | 0.145 | 17 ms |
| Frozen MobileNetV3 | 92.59% | 0.912 | 25.7% | 0.220 | 23 ms |

Lab: 4,235 PlantVillage photos, 19 classes. Field: 1,380 PlantDoc photos, the 15 classes both sets have.

## Limits and bias

- **The lab-to-field gap.** It learned from single leaves on a plain background. Overlapping leaves, soil, hands
  and changing light are new to it.
- **It uses the background.** The corn rust photos in PlantVillage have a black background. With the leaf painted
  over, the model still says "rust" for 99% of them. With the black removed, it finds 65%. In the field it finds
  fewer than 10%.
- **In the field it sees disease everywhere.** It calls half of the healthy tomato leaves "late blight".
- **It can be sure and wrong.** When it is at least 95% sure, it is right only 44% of the time in the field.
- **Only four crops and 19 conditions.** Shown a mango leaf, or no leaf at all, it still names one of them.
- **Four classes were never tested in the field:** healthy corn, healthy potato, spider mites and target spot.
- PlantDoc's labels are not perfect: where a photo is in the set twice, the two labels often disagree.
- The Hindi names in the demo are ours and have not been checked by an expert.

## How to use it

From a copy of [our repository](https://github.com/bhaveshvinodpatil20/ai-journey), in the `02-fasal-doctor`
folder:

```python
from pathlib import Path

from src.predictor import Predictor
from src.settings import Settings

predictor = Predictor(
    Settings(model_repo="ai-journey-india/fasal-doctor-efficientnet-b0", model_version="v0.1.0")
)
predictor.load()
answer = predictor.predict(Path("app/examples/4-tomato.jpg").read_bytes())
print(answer["en"], answer["hi"], answer["confidence"])
```
