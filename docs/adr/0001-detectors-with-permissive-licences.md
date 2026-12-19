# 0001: Detectors with permissive licences for Sadak Suraksha

- **Status:** accepted
- **Date:** 2026-12-16
- **Project:** 04 Sadak Suraksha
- **Decided by:** Raj, Bhavesh

## Context

Sadak Suraksha finds potholes and cracks in road photos. We need two detectors to compare, and both have
to fit these limits:

- **Licence:** our code is MIT, and we want a customer to be able to use it in a closed product.
- **Serving:** the winner runs as a web API on a CPU.
- **Training:** our laptop GPU has 4 GB. Colab is the fallback.

The best-known choice, the Ultralytics YOLO package, is under AGPL-3.0. As we read it, anyone who offers a
service built on AGPL code must also offer that service's source code to its users. That is a lot to ask of
a customer, and it doesn't fit an MIT repo.

## Decision

Compare two detectors whose code is permissively licensed:

- **Baseline:** SSDLite with a MobileNetV3 backbone, from torchvision (BSD-3-Clause).
- **Challenger:** RT-DETRv2 with an R18 backbone, from Hugging Face Transformers (Apache-2.0).

## Alternatives

| Option | Good | Bad | Why not |
|---|---|---|---|
| Ultralytics YOLO | Fast, easy to train, many tutorials | AGPL-3.0, or a paid licence | The licence would pass to our customers |
| Faster R-CNN (torchvision) | BSD-3-Clause, well understood | Heavy for a CPU | Too slow for the demo we want |
| YOLOX | Apache-2.0 | One more codebase to install and keep working | Little gain over two libraries we already use |

## Consequences

- Anyone can reuse our detection code, including in a closed product.
- We write more of the training code ourselves, with fewer ready-made recipes.
- RT-DETRv2 may not train in 4 GB. We try a small batch with gradient accumulation first, and use Colab if
  it doesn't fit.
- **The data has its own licence.** RDD2022 is CC BY-SA 4.0, which is share-alike, so we release the trained
  weights under the same licence. A customer who needs other terms has to train on their own photos.
- RDD2022 has boxes but no masks, so we skip the segmentation part (lesson 12).

We would look at this again if a dataset with masks and a clear licence appears, or if neither model meets
the success criteria.

## What we measured

*Added on 2026-12-20, after the training. The decision above stands.*

| | SSDLite | RT-DETRv2 |
|---|---|---|
| mAP@0.5, India | **0.208** (0.175 to 0.260) | 0.179 (0.162 to 0.204) |
| mAP@0.5, other countries | 0.297 | **0.427** |
| AP@0.5 for potholes, India | 0.175 | **0.230** |
| CPU time for one photo (ONNX, p95) | **35 ms** | 176 ms |
| Download for the browser | **4.6 MB** | 40.5 MB |
| Training on the 4 GB laptop | 33 minutes, 2.2 GB | 63 minutes, 2.6 GB for a step |

- **Speed against accuracy:** RT-DETRv2 costs five times the time and nine times the download. In five countries that buys 0.13
  more mAP@0.5. In India it buys more potholes, but no better score overall.
- **So SSDLite is the first choice** in the demo for Indian roads, and RT-DETRv2 the second on the same page. For a customer with
  roads like those in Japan or the United States, and a server instead of a phone, we would take RT-DETRv2.
- **RT-DETRv2 fits in 4 GB,** at 512 instead of 640 pixels. We didn't need Colab.
- **Both run in a browser,** so the demo needs no server after all.
- **Neither is good enough for a real survey:** in India both find about one damage in five. The numbers, the errors and the
  reasons are in the [README](../../04-sadak-suraksha/README.md#results).
- **The licence of the data holds for the weights:** both models are published under CC BY-SA 4.0.
