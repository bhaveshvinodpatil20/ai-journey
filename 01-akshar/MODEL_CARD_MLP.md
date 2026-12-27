---
license: mit
language:
  - hi
library_name: numpy
pipeline_tag: image-classification
tags:
  - handwriting
  - devanagari
  - numpy
  - from-scratch
  - india
  - ai-journey
metrics:
  - accuracy
  - f1
model-index:
  - name: akshar-mlp-numpy
    results:
      - task:
          type: image-classification
          name: Image classification
        dataset:
          name: "UCI Devanagari Handwritten Character Dataset, test split"
          type: uci-devanagari-handwritten
          split: test
        metrics:
          - type: "accuracy"
            value: 0.9520
            name: "Accuracy"
          - type: "f1"
            value: 0.9520
            name: "Macro-F1"
---

# Akshar MLP, written from scratch in NumPy

Reads **one** handwritten Devanagari consonant or digit from a picture, with a two-layer neural network
built without any deep learning library: our own forward pass, backpropagation and SGD.

It is the baseline of our project, made for learning. For real use, take the more accurate
[akshar-cnn](https://huggingface.co/ai-journey-india/akshar-cnn).

## Model

| | |
|---|---|
| Version | `v0.1.0` |
| Built by | [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) |
| Architecture | 1024 pixels, one hidden layer of 512 with ReLU, 46 outputs with softmax |
| Size | 2.19 MB, 548,398 parameters |
| Input | One 32 x 32 grey image as 1024 numbers, 0 = paper, 1 = ink, the letter centred with its longest side at 28 pixels |
| Output | 46 scores: 36 consonants (क to ज्ञ) and 10 digits (० to ९) |

The weights are in `model.safetensors` as `W1`, `b1`, `W2` and `b2`. Its metadata holds the list of
characters, in order.

## Intended use

- **Made for:** showing how backpropagation works, and as the baseline that a better model has to beat.
- **Not for:** giving marks, testing or ranking children, reading words, forms or documents, or any
  decision about a person.

## Training data

[UCI Devanagari Handwritten Character Dataset](https://archive.ics.uci.edu/dataset/389/devanagari+handwritten+character+dataset)
by Shailesh Acharya and Prashnna Gyawali, 2015, [doi:10.24432/C5XS53](https://doi.org/10.24432/C5XS53),
licence **CC BY 4.0**. We cropped, scaled and centred the images again with our own code.

Train 68,987 images, validation 9,200, test 13,800 (the authors' own test set, 300 per class). 13
training images that were exact copies of a validation or test image were left out.

## Training

On a laptop CPU, in NumPy: 12 epochs in 78 seconds, batch size 128, SGD with momentum 0.9, learning rate
0.1 falling along a cosine, weight decay 1e-4, no augmentation. Before training, the gradients were
compared with numerical ones on 510 weights: the largest relative gap was 5.9e-06.

## Evaluation

Both models on the same 13,800 test images. Latency is for one 1000 x 1000 picture on a laptop CPU
(8 cores, 16 threads), with decoding and preprocessing.

| Model | Accuracy | Macro-F1 | Worst class | CPU latency, p95 |
|---|---|---|---|---|
| **MLP baseline** | **95.20%** | **0.9520** | 89.3% (ध) | 24.0 ms |
| Akshar CNN | 99.48% | 0.9948 | 97.3% (ब) | 29.6 ms |

Its most common mistakes are ध read as थ, ङ as ड, and भ as म.

## Limits and bias

- **No vowels and no matras.** The dataset has none. Shown अ or कि, the model still names one of its 46
  characters.
- **It overfits.** The training loss ends near 0.02 and the validation loss near 0.17.
- **It is sensitive to position.** It reads 1024 separate numbers, not a picture, so a letter that is
  not centred will confuse it.
- **Who wrote the training letters is not described.** We don't know their ages or regions, or whether
  any of them were children. The same person may be in both training and test, so expect a lower score on
  new handwriting.
- **Phone photos have not been measured.**

## Ethics

About one letter in twenty is read wrongly, and a child could be told that a correct letter is wrong.
Use this model to learn from, not to check children's work. Children's handwriting is personal: don't
keep the pictures.

## How to use it

NumPy is all it needs:

```python
import json

import numpy as np
from huggingface_hub import hf_hub_download
from safetensors import safe_open

path = hf_hub_download("ai-journey-india/akshar-mlp-numpy", "model.safetensors", revision="v0.1.0")
with safe_open(path, framework="numpy") as f:
    W1, b1, W2, b2 = (f.get_tensor(name) for name in ("W1", "b1", "W2", "b2"))
    labels = json.loads(f.metadata()["labels"])


def read(image):
    """image: 32 x 32 floats, 0 = paper, 1 = ink, letter centred."""
    hidden = np.maximum(image.reshape(1, -1) @ W1 + b1, 0)
    return labels[int((hidden @ W2 + b2).argmax())]
```

The code that trains it and prepares the images is in
[our repository](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/01-akshar).
