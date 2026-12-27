---
license: mit
library_name: pytorch
pipeline_tag: unconditional-image-generation
tags:
  - vae
  - kolam
  - generative-art
  - india
  - ai-journey
model-index:
  - name: kolam-kala-vae
    results:
      - task:
          type: unconditional-image-generation
          name: Image generation
        dataset:
          name: "1,000 random samples checked against the drawing rules"
          type: generated-kolams
          split: generated
        metrics:
          - type: "valid_share"
            value: 0.607
            name: "Drawings that follow every rule"
          - type: "valid_and_different"
            value: 607
            name: "Valid and different, of 1,000"
          - type: "valid_different_new"
            value: 570
            name: "Valid, different and new, of 1,000"
          - type: "kid_x1000"
            value: 4.6
            name: "KID x 1000 (lower is better)"
---

# Kolam Kala: a convolutional VAE

Draws new dot-grid kolams, 64 x 64 pixels, from 32 random numbers. This is the baseline of
[Kolam Kala](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/03-kolam-kala) and one of the two models
in the [demo](https://huggingface.co/spaces/ai-journey-india/kolam-kala).

> **Kolam is a living art of Tamil Nadu**, drawn by hand with rice flour, mostly by women, fresh every morning. This
> model has never seen one of their kolams. It learned from patterns that our own program drew by rule. We made it to
> celebrate the art and to learn how such models work, not to replace the artists.

## Model

| | |
|---|---|
| Version | `v0.1.0` |
| Built by | [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) |
| Architecture | Four convolutions down to 4 x 4, a latent space of 32 numbers, four transposed convolutions back up |
| Size | 7.1 MB, 1,776,065 parameters. Drawing needs only the decoder: 824,257 parameters |
| Input | 32 random numbers from a standard normal distribution |
| Output | One grey picture, 64 x 64, from 0 (floor) to 1 (rice flour) |

`model.safetensors` holds encoder and decoder. `model.onnx` (1.7 MB) holds only the decoder, for the browser, with
its weights stored in 16 bits.

## Intended use

- **Made for:** learning what a VAE does, and playing with patterns.
- **Not for:** passing the pictures off as hand-made kolams or as the work of a kolam artist.

## Training data

18,000 kolams from [our own generator](https://github.com/bhaveshvinodpatil20/ai-journey/blob/main/03-kolam-kala/src/kolam_gen.py),
MIT, plus 1,000 for validation and 1,000 for the test. 7 x 7 dots in three shapes, and every kolam looks the same after a
quarter turn. No two are the same, even when turned or mirrored.

## Training

One RTX 3050 Ti laptop GPU (4 GB), fp16, batch size 256, AdamW with a one-cycle learning rate (2e-3 at its peak),
40 epochs, about one minute. The loss is binary cross-entropy for every pixel plus the KL divergence, which gets its full
weight after ten epochs.

## Evaluation

1,000 random samples, nothing picked, against the rules of our generator:

| | Real test kolams | [VAE](https://huggingface.co/ai-journey-india/kolam-kala-vae) | [DCGAN](https://huggingface.co/ai-journey-india/kolam-kala-dcgan) |
|---|---|---|---|
| **Valid:** follows every rule | 100% | **60.7%** | 14.0% |
| · same after a quarter turn | 100% | **79.3%** | 15.2% |
| · closed loops, no loose ends | 100% | 76.3% | **94.4%** |
| · dots on the grid | 100% | 79.5% | **95.1%** |
| **Diversity:** valid and different, of 1,000 | 1,000 | **607** | 25 |
| · average distance between two drawings | 15.8 | **14.5** | 10.0 |
| **Memorisation:** valid ones that are in the training set (chance: 8.1%) | 0% | **6.1%** | 37.1% |
| · distance to the nearest training kolam (fresh kolams: 4.7) | 4.7 | 5.4 | 4.9 |
| **Valid, different and new,** of 1,000 (fresh kolams: 918) | 1,000 | **570** | 20 |
| KID x 1000, lower is better | 0.0 | **4.6** | 188.1 |

**Valid** means that a drawing follows all three rules without a single mistake. "Chance" and "fresh" are 1,000 new random
kolams from our generator: that is what a perfect model would reach. Details are in [the evaluation notebook](https://github.com/bhaveshvinodpatil20/ai-journey/blob/main/03-kolam-kala/notebooks/03_evaluation.ipynb).

## Limits and bias

- **39 of 100 samples break a rule.** Most often a corner is only half drawn, or one crossing doesn't match the
  others. The choices in a kolam are yes or no, the latent numbers are continuous, and points in between give something
  in between.
- **Only one kind of kolam:** 7 x 7 dots, looped lines (*sikku*), quarter-turn symmetry. Real kolams are far richer: other
  grids, free forms, flowers, birds and lamps.
- "Valid" means that a drawing follows the rules of our generator. It doesn't mean that it is beautiful or that an
  artist would call it a good kolam. No kolam artist has judged these pictures.
- It draws at 64 x 64 pixels. The demo enlarges the picture with smooth edges.

## How to use it

From a copy of [our repository](https://github.com/bhaveshvinodpatil20/ai-journey), in the `03-kolam-kala` folder:

```python
import torch
from huggingface_hub import hf_hub_download

from src.vae import VAE, sample_vae
from src.weights import load_model

path = hf_hub_download("ai-journey-india/kolam-kala-vae", "model.safetensors", revision="v0.1.0")
model = load_model(VAE, path)
kolams = sample_vae(model, torch.randn(4, model.latent))  # 4 x 64 x 64, from 0 to 1
```
