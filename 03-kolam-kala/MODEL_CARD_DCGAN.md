---
license: mit
library_name: pytorch
pipeline_tag: unconditional-image-generation
tags:
  - gan
  - dcgan
  - kolam
  - generative-art
  - india
  - ai-journey
model-index:
  - name: kolam-kala-dcgan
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
            value: 0.140
            name: "Drawings that follow every rule"
          - type: "valid_and_different"
            value: 25
            name: "Valid and different, of 1,000"
          - type: "valid_different_new"
            value: 20
            name: "Valid, different and new, of 1,000"
          - type: "kid_x1000"
            value: 188.1
            name: "KID x 1000 (lower is better)"
---

# Kolam Kala: a DCGAN

Draws new dot-grid kolams, 64 x 64 pixels, from 100 random numbers. This is the challenger of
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
| Architecture | The generator of the DCGAN paper ([Radford, Metz and Chintala, 2015](https://arxiv.org/abs/1511.06434)): five transposed convolutions with batch norm |
| Size | 4.4 MB, 1,099,201 parameters |
| Input | 100 random numbers from a standard normal distribution |
| Output | One grey picture, 64 x 64, from -1 (floor) to 1 (rice flour) |

`model.safetensors` holds the generator. `model.onnx` (2.2 MB) is the same for the browser, with its weights
stored in 16 bits and an output from 0 to 1. The discriminator is not published.

## Intended use

- **Made for:** learning what a GAN does, and playing with patterns.
- **Not for:** passing the pictures off as hand-made kolams or as the work of a kolam artist.

## Training data

18,000 kolams from [our own generator](https://github.com/bhaveshvinodpatil20/ai-journey/blob/main/03-kolam-kala/src/kolam_gen.py),
MIT. 7 x 7 dots in three shapes, and every kolam looks the same after a quarter turn. No two are the same, even when
turned or mirrored.

## Training

One RTX 3050 Ti laptop GPU (4 GB), fp16, batch size 64, Adam (2e-4, β1 = 0.5), 60 epochs, about seven minutes. Binary
cross-entropy with label smoothing (0.9 for real pictures). The published weights are a slow average over the training.

With the discriminator from the paper, our generator collapsed: it drew the same kolam for every input. Three changes to the
discriminator fixed that: it sees how much the pictures of a batch differ, it sees every picture together with its three
quarter turns, and it gets a gradient penalty (R1) instead of batch norm. **The second change is a hint from us** about
the symmetry of the data. The VAE got no such hint.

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

- **86 of 100 samples break a rule**, nearly always the symmetry: one or more crossings don't match the others.
- **It repeats itself.** 1,000 samples held only 25 different valid kolams. It never draws the octagon, one of the three
  shapes in the training data, and it prefers patterns with many crossings.
- **Another training run can come out quite differently.** A shorter trial with another seed reached 34% valid drawings with
  151 different ones. We publish the run that we had planned, not the luckiest one.
- If you want varied kolams, use [the VAE](https://huggingface.co/ai-journey-india/kolam-kala-vae).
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

from src.dcgan import Generator, sample_gan
from src.weights import load_model

path = hf_hub_download("ai-journey-india/kolam-kala-dcgan", "model.safetensors", revision="v0.1.0")
model = load_model(Generator, path)
kolams = sample_gan(model, torch.randn(4, model.latent))  # 4 x 64 x 64, from 0 to 1
```
