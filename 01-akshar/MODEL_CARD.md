---
license: mit
language:
  - hi
library_name: pytorch
pipeline_tag: image-classification
tags:
  - handwriting
  - devanagari
  - india
  - ai-journey
metrics:
  - accuracy
  - f1
model-index:
  - name: akshar-cnn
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
            value: 0.9948
            name: "Accuracy"
          - type: "f1"
            value: 0.9948
            name: "Macro-F1"
---

# Akshar CNN

Reads **one** handwritten Devanagari consonant or digit from a picture. This is the model behind the
[Akshar demo](https://huggingface.co/spaces/ai-journey-india/akshar).

It is the challenger of our project. The baseline it was compared with is
[akshar-mlp-numpy](https://huggingface.co/ai-journey-india/akshar-mlp-numpy).

## Model

| | |
|---|---|
| Version | `v0.1.0` |
| Built by | [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) |
| Architecture | Three blocks of two 3x3 convolutions (32, 64, 128 filters) with batch norm, then average pooling and one linear layer |
| Size | 1.18 MB, 292,814 parameters |
| Input | One 32 x 32 grey image, 0 = paper, 1 = ink, the letter centred with its longest side at 28 pixels |
| Output | 46 scores: 36 consonants (क to ज्ञ) and 10 digits (० to ९) |

The weights are in `model.safetensors`. Its metadata holds the list of characters, in order.

## Intended use

- **Made for:** helping a teacher go through handwriting practice sheets, one letter at a time, and for
  learning how a small CNN works.
- **Not for:** giving marks, testing or ranking children, reading words, forms or documents, or any
  decision about a person.

## Training data

[UCI Devanagari Handwritten Character Dataset](https://archive.ics.uci.edu/dataset/389/devanagari+handwritten+character+dataset)
by Shailesh Acharya and Prashnna Gyawali, 2015, [doi:10.24432/C5XS53](https://doi.org/10.24432/C5XS53),
licence **CC BY 4.0**. We cropped, scaled and centred the images again with our own code.

| Split | Images | Per class |
|---|---|---|
| Train | 68,987 | 1,487 to 1,500 |
| Validation | 9,200 | 200 |
| Test (the authors' own test set) | 13,800 | 300 |

13 training images that were exact copies of a validation or test image were left out.

## Training

One RTX 3050 Ti laptop GPU (4 GB), fp16, batch size 256, AdamW with a one-cycle learning rate (2e-3 at
its peak), about 9 minutes. Early stopping on validation accuracy kept epoch 16 of 20. Augmentation:
rotation up to 10 degrees, shift up to 2 pixels, zoom up to 10%. **No flips**, because a mirrored letter
is a different shape.

## Evaluation

Both models on the same 13,800 test images. Latency is for one 1000 x 1000 picture on a laptop CPU
(8 cores, 16 threads), with decoding and preprocessing.

| Model | Accuracy | Macro-F1 | Worst class | CPU latency, p95 |
|---|---|---|---|---|
| **Akshar CNN** | **99.48%** | **0.9948** | 97.3% (ब) | 29.6 ms |
| MLP baseline | 95.20% | 0.9520 | 89.3% (ध) | 24.0 ms |

Its most common mistakes are look-alikes: ब read as व, ध as घ, द as ढ.

## Limits and bias

- **No vowels and no matras.** The dataset has none. Shown अ or कि, the model still names one of its 46
  characters, and it may sound sure.
- **One letter at a time.** It does not find letters on a page.
- **Who wrote the training letters is not described.** We don't know their ages or regions, or whether
  any of them were children. The same person may be in both training and test, so expect a lower score on
  new handwriting.
- **Phone photos have not been measured.** The test images are clean and already cropped. Shadows, ruled
  lines and faint pencil will cause more mistakes.
- Some test labels look wrong to us, so the last half percent should not be taken too literally.

## Ethics

- A wrong answer can tell a child that a correct letter is wrong. A teacher should always have the last
  word. The demo says so when the model is less than 95% sure, but 13 of its 72 test mistakes were made
  with more confidence than that.
- Children's handwriting is personal. Crop to the letter, leave out names and faces, and don't keep the
  pictures. The public demo works inside the browser and never receives them.

## How to use it

From a copy of [our repository](https://github.com/bhaveshvinodpatil20/ai-journey), in the `01-akshar`
folder:

```python
from pathlib import Path

from src.predictor import Predictor
from src.settings import Settings

predictor = Predictor(Settings(model_repo="ai-journey-india/akshar-cnn", model_version="v0.1.0"))
predictor.load()
print(predictor.predict(Path("app/examples/1-ka.png").read_bytes()))
```
