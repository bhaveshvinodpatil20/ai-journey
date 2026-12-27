---
license: cc-by-sa-4.0 # same as RDD2022, which is share-alike
language:
  - en
  - hi
library_name: pytorch
pipeline_tag: object-detection
tags:
  - object-detection
  - road-damage
  - pothole
  - ssdlite
  - onnx
  - india
  - ai-journey
model-index:
  - name: sadak-suraksha-ssdlite
    results:
      - task:
          type: object-detection
          name: Object detection
        dataset:
          name: "RDD2022, India, test split"
          type: rdd2022-india
          split: test
        metrics:
          - type: "mAP@0.5"
            value: 0.208
            name: "mAP@0.5"
          - type: "mAP@0.5:0.95"
            value: 0.076
            name: "mAP@0.5:0.95"
      - task:
          type: object-detection
          name: Object detection
        dataset:
          name: "RDD2022, five other countries, test split"
          type: rdd2022-other
          split: test
        metrics:
          - type: "mAP@0.5"
            value: 0.297
            name: "mAP@0.5"
          - type: "mAP@0.5:0.95"
            value: 0.120
            name: "mAP@0.5:0.95"
---

# Sadak Suraksha: SSDLite

Finds potholes and three kinds of crack in a road photo. Small enough for a phone. This is the baseline of
[Sadak Suraksha](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/04-sadak-suraksha) and the fast model in the
[demo](https://huggingface.co/spaces/ai-journey-india/sadak-suraksha).

> **A demo, not a road survey.** On Indian roads it finds only about one in five cracks and potholes, and about half of its boxes are right. If
> it finds nothing, that doesn't mean the road is fine. Don't plan repairs with it, and don't drive by it.

## Model

| | |
|---|---|
| Version | `v0.1.0` |
| Built by | [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) |
| Architecture | SSDLite with a MobileNetV3-Large backbone, from torchvision (BSD-3-Clause). Our anchors are smaller and flatter, and it also learns from roads without damage |
| Size | 9.2 MB, 2,248,100 parameters |
| Input | One RGB photo, stretched to 320 x 320, values from 0 to 1 |
| Output | Boxes, scores and classes: longitudinal crack, transverse crack, alligator crack, pothole |

`model.safetensors` holds the weights for our PyTorch code. `model.onnx` (4.6 MB) is the same model for the browser, with its
weights stored in 16 bits. It gives 3,234 boxes as shares of the photo and their four scores, and still needs non-maximum
suppression at an IoU of 0.5.

## Intended use

- **Made for:** learning how object detection works, and showing how much a score depends on the country.
- **Not for:** official road surveys, repair plans, payments to contractors, insurance, or warnings to drivers.

## Training data

[RDD2022](https://doi.org/10.6084/m9.figshare.21431547) by Deeksha Arya, Hiroya Maeda, Sanjay Kumar Ghosh, Durga Toshniwal
and Yoshihide Sekimoto (2022), [arXiv:2209.08538](https://arxiv.org/abs/2209.08538): road photos from India, Japan, Czechia,
Norway, the United States and China.

21,455 photos for training, 3,713 for validation and 5,757 for the test. 1,533 photos that look almost the same as a
held-out one were left out. We take the labels from the authors' own file. The copy `dronefreak/RDD2022` on the Hub has wrong
pothole labels.

**Share-alike:** RDD2022 is CC BY-SA 4.0 and asks that work built on it is shared under the same terms, so these weights are
**CC BY-SA 4.0** too. If you build on them, credit the dataset and keep the licence. Our code is MIT. The starting weights
(torchvision's `SSDLite320_MobileNet_V3_Large_Weights.COCO_V1`) learned from COCO.

## Training

One RTX 3050 Ti laptop GPU (4 GB), fp16, batch size 32, AdamW with a one-cycle learning rate (1e-3 at its peak), 12 epochs, 33
minutes. Random windows, mirror images and other light. 80% of the training photos show damage, 20% are clean roads. We kept
the epoch with the best mAP@0.5 on the validation photos.

## Evaluation

1,155 test photos from India and 4,602 from the other five countries:

| | [SSDLite](https://huggingface.co/ai-journey-india/sadak-suraksha-ssdlite) | [RT-DETRv2](https://huggingface.co/ai-journey-india/sadak-suraksha-rtdetr) |
|---|---|---|
| **India**, mAP@0.5 | **0.208** (0.175 to 0.260) | 0.179 (0.162 to 0.204) |
| **India**, mAP@0.5:0.95 | **0.076** | 0.073 |
| **India**, AP@0.5 for potholes | 0.175 | **0.230** |
| **India**, AP@0.5 for alligator cracks | **0.488** | 0.353 |
| **India**, AP@0.5 for longitudinal cracks | 0.089 | **0.119** |
| **Other countries**, mAP@0.5 | 0.297 (0.279 to 0.313) | **0.427** (0.409 to 0.446) |
| **Other countries**, mAP@0.5:0.95 | 0.120 | **0.211** |
| CPU time for one photo with ONNX, p95 | **35 ms** | 176 ms |

In brackets: where 95% of the scores fall when the test photos are drawn again at random. In India the two can't be told apart
for sure. The Indian test has only 13 transverse cracks, so that class says nothing there. Details are in
[the evaluation notebook](https://github.com/bhaveshvinodpatil20/ai-journey/blob/main/04-sadak-suraksha/notebooks/03_evaluation.ipynb).

## Limits and bias

- **It misses most damage in India:** at its best limit, a confidence of 25%, it finds 22% of it and 14% of the potholes. 55% of its
  boxes are right.
- **Small potholes are the hardest.** Of the smallest fifth, less than 6% of the photo wide, it finds 7%.
- **Shadows, damp patches, worn lane lines and trails of oil drops** are sometimes taken for damage.
- **It never learned wet roads.** Nearly all the Indian photos were taken on dry, sunny days.
- **India here means Delhi, Gurugram and Haryana,** seen from a car. Hills, the coast and village roads are missing.
- **The labels aren't perfect.** Some clear damage in the Indian photos has no label, and one cracked area often has several
  boxes. That hurts the training, and it makes our scores a little too strict.
- **The same road can be on both sides.** We removed near-duplicates, but not every photo of the same place. On roads that are
  really new, expect a little less.
- It knows nothing about depth, traffic or how urgent a repair is. The repair priority in the demo is our own simple rule.
- The Hindi names in the demo are ours, and no engineer has checked them.

## How to use it

From a copy of [our repository](https://github.com/bhaveshvinodpatil20/ai-journey), in the `04-sadak-suraksha` folder:

```python
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from src.labels import NAMES
from src.ssdlite import SIDE, build, to_tensor
from src.weights import load_weights

repo, version = "ai-journey-india/sadak-suraksha-ssdlite", "v0.1.0"
model = load_weights(build(), hf_hub_download(repo, "model.safetensors", revision=version))

photo = Image.open("app/examples/4-mixed.jpg").convert("RGB")
x = to_tensor(np.array(photo.resize((SIDE, SIDE), Image.BILINEAR))[None], "cpu")
with torch.inference_mode():
    found = model(list(x))[0]
for box, label, score in zip(found["boxes"], found["labels"], found["scores"]):
    if score >= 0.25:
        corners = (box / SIDE).tolist()  # left, top, right, bottom as shares of the photo
        print(NAMES[label - 1], f"{score:.0%}", corners)
```
