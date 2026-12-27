---
license: cc-by-sa-4.0 # same as RDD2022, which is share-alike
language:
  - en
  - hi
library_name: transformers
pipeline_tag: object-detection
base_model: PekingU/rtdetr_v2_r18vd
tags:
  - object-detection
  - road-damage
  - pothole
  - rt-detr
  - onnx
  - india
  - ai-journey
model-index:
  - name: sadak-suraksha-rtdetr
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
            value: 0.179
            name: "mAP@0.5"
          - type: "mAP@0.5:0.95"
            value: 0.073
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
            value: 0.427
            name: "mAP@0.5"
          - type: "mAP@0.5:0.95"
            value: 0.211
            name: "mAP@0.5:0.95"
---

# Sadak Suraksha: RT-DETRv2

Finds potholes and three kinds of crack in a road photo. This is the challenger of
[Sadak Suraksha](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/04-sadak-suraksha) and the more accurate model in
the [demo](https://huggingface.co/spaces/ai-journey-india/sadak-suraksha).

> **A demo, not a road survey.** On Indian roads it finds only about one in five cracks and potholes, and four in ten of its boxes are right. If
> it finds nothing, that doesn't mean the road is fine. Don't plan repairs with it, and don't drive by it.

## Model

| | |
|---|---|
| Version | `v0.1.0` |
| Built by | [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) |
| Architecture | [RT-DETRv2 with an R18 backbone](https://huggingface.co/PekingU/rtdetr_v2_r18vd) (Apache-2.0), with new class layers |
| Size | 80.5 MB, 20,077,024 parameters |
| Input | One RGB photo, stretched to 512 x 512, values from 0 to 1 |
| Output | 300 boxes with scores for longitudinal crack, transverse crack, alligator crack and pothole. No non-maximum suppression needed |

The repo opens directly with Transformers. `model.onnx` (40.5 MB) is the same model for the browser, with its weights stored in
16 bits. It gives 300 boxes as shares of the photo and their four scores.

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
([PekingU/rtdetr_v2_r18vd](https://huggingface.co/PekingU/rtdetr_v2_r18vd)) learned from COCO.

## Training

One RTX 3050 Ti laptop GPU (4 GB), fp16, batch size 8 with two steps of gradient accumulation, AdamW (1e-4, and 1e-5 for the
backbone) with a cosine schedule, 4 epochs, 63 minutes. Random windows, mirror images and other light. 80% of the training
photos show damage, 20% are clean roads. We kept the epoch with the best mAP@0.5 on the validation photos.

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

- **It misses most damage in India:** at its best limit, a confidence of 45%, it finds 21% of it, and also 21% of the potholes. 42% of
  its boxes are right.
- **Small potholes are the hardest.** Of the smallest fifth, less than 6% of the photo wide, it finds 14%.
- **Shadows, damp patches, worn lane lines and trails of oil drops** are sometimes taken for damage.
- **It never learned wet roads.** Nearly all the Indian photos were taken on dry, sunny days.
- **India here means Delhi, Gurugram and Haryana,** seen from a car. Hills, the coast and village roads are missing.
- **The labels aren't perfect.** Some clear damage in the Indian photos has no label, and one cracked area often has several
  boxes. That hurts the training, and it makes our scores a little too strict.
- **The same road can be on both sides.** We removed near-duplicates, but not every photo of the same place. On roads that are
  really new, expect a little less.
- **It sometimes repeats itself.** About 7% of its boxes show the same damage a second time.
- It knows nothing about depth, traffic or how urgent a repair is. The repair priority in the demo is our own simple rule.
- The Hindi names in the demo are ours, and no engineer has checked them.

## How to use it

```python
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection

name, version = "ai-journey-india/sadak-suraksha-rtdetr", "v0.1.0"
processor = AutoImageProcessor.from_pretrained(name, revision=version)
model = AutoModelForObjectDetection.from_pretrained(name, revision=version).eval()

photo = Image.open("road.jpg").convert("RGB")
with torch.inference_mode():
    answer = model(**processor(images=photo, return_tensors="pt"))
found = processor.post_process_object_detection(
    answer, threshold=0.45, target_sizes=[(photo.height, photo.width)]
)[0]
for box, label, score in zip(found["boxes"], found["labels"], found["scores"]):
    print(model.config.id2label[label.item()], f"{score:.0%}", box.tolist())  # corners in pixels
```
