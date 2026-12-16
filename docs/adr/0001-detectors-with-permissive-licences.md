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
