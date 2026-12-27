# 02 · Fasal Doctor: crop disease from a leaf photo

> Names the most likely disease on one leaf of corn, bell pepper, potato or tomato, in English and Hindi, and shows where the model looked.

[![Live demo: Hugging Face Space](https://img.shields.io/badge/Live_demo-Hugging_Face_Space-2ea44f?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/ai-journey-india/fasal-doctor)
[![Model: EfficientNet-B0](https://img.shields.io/badge/Model-EfficientNet--B0-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/ai-journey-india/fasal-doctor-efficientnet-b0)
[![Model: CNN from scratch](https://img.shields.io/badge/Model-CNN_from_scratch-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/ai-journey-india/fasal-doctor-scratch-cnn)
[![CI](https://github.com/bhaveshvinodpatil20/ai-journey/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/bhaveshvinodpatil20/ai-journey/actions/workflows/ci.yml)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-blue)](../LICENSE)
[![Weights: CC BY-SA 3.0](https://img.shields.io/badge/Weights-CC_BY--SA_3.0-lightgrey)](#data-and-licence)

**▶ [Try the live demo](https://huggingface.co/spaces/ai-journey-india/fasal-doctor)** · version `v0.1.0`, published · part of [ai-journey](../README.md)

[![Fasal Doctor: a corn leaf, the three most likely diseases, and a heatmap of where the model looked](screenshot.png)](https://huggingface.co/spaces/ai-journey-india/fasal-doctor)

*The live demo on a lab photo from PlantVillage (CC BY-SA 3.0), with the Grad-CAM heatmap.*

## Highlights

- **98.6% in the lab, 28.8% in the field.** We tested on photos from real fields that no model had seen, and report the gap instead of the lab score.
- **We found out why:** the model is right on 99% of the lab's corn rust photos *with the leaf painted over*. It had learned the background.
- **No leaks in the split.** Whole leaves stay together. A random split would have put 98% of the test leaves in the training set too.

> **The main lesson:** our best model is right on **98.6%** of lab photos and on **28.8%** of photos from
> real fields. Don't decide what to spray with it. Ask your local Krishi Vigyan Kendra.

## How it works

```mermaid
flowchart LR
    I["Photo of one leaf"] --> R["Resize to 224 px"]
    R --> M["EfficientNet-B0<br/>fine-tuned on lab photos"]
    M --> T["Three most likely answers<br/>English and Hindi"]
    M --> G["Grad-CAM<br/>where it looked"]
    T --> W["Always: ask your local<br/>Krishi Vigyan Kendra"]
    G --> W
```

<details>
<summary><b>Two models, one evaluation: baseline against challenger</b></summary>

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Bhavesh | Raj |
| **Idea** | a small CNN trained from scratch, at 128 px | EfficientNet-B0 with ImageNet weights, at 224 px: first only a new head, then the last three blocks with a lower learning rate |
| **Notebook** | [01_cnn_from_scratch.ipynb](notebooks/01_cnn_from_scratch.ipynb) | [02_transfer_learning.ipynb](notebooks/02_transfer_learning.ipynb) |

Both models meet in one shared notebook, [03_evaluation.ipynb](notebooks/03_evaluation.ipynb): same photos,
same metrics, same machine, and the same training loop before that. A frozen MobileNetV3-Large with a new last
layer is an extra row, for comparison only.

</details>

## Results

All models on the same photos, measured in [03_evaluation.ipynb](notebooks/03_evaluation.ipynb) on one
laptop (CPU: 8 cores, 16 threads).

| | Baseline: CNN from scratch | Challenger: EfficientNet-B0 | Comparison only: frozen MobileNetV3 |
|---|---|---|---|
| **Lab** accuracy, 19 classes | 96.15% | **98.63%** | 92.59% |
| **Lab** macro-F1, 19 classes | 0.951 | **0.984** | 0.912 |
| **Lab** macro-F1, the 15 shared classes | 0.955 | **0.983** | 0.920 |
| **Field** accuracy, 15 classes | 17.5% | **28.8%** | 25.7% |
| **Field** macro-F1, 15 classes | 0.145 | **0.253** | 0.220 |
| **Drop in macro-F1, lab to field** | -81 points | -73 points | -70 points |
| Parameters | **1,178,099** | 4,031,887 | 2,990,211 |
| Model file | **4.7 MB** | 16.3 MB | 12.1 MB |
| CPU latency, p95 | **17 ms** | 26 ms | 23 ms |

Always naming the most common field class would give 13.3% accuracy. Accuracy for each crop:

| | Corn | Bell pepper | Potato | Tomato | At least the crop is right |
|---|---|---|---|---|---|
| EfficientNet-B0, lab | 97.3% | 99.7% | 99.1% | 98.8% | 99.8% |
| EfficientNet-B0, field | 32.8% | 34.4% | 29.4% | 25.5% | 74.6% |
| Scratch CNN, lab | 94.0% | 99.5% | 97.6% | 96.1% | 99.4% |
| Scratch CNN, field | 18.2% | 12.0% | 18.6% | 17.8% | 55.8% |

<details>
<summary><b>How to read this, which one ships and why, and where it goes wrong</b></summary>

**Which one ships, and why:** EfficientNet-B0. It is the best of the three in both tests. It ships as a
lesson with a warning on it, not as a tool to farm with.

**What the gap means for the farmer:** about 7 of 10 answers would be wrong. In the field the model sees
disease everywhere: it calls half of the healthy tomato leaves "late blight", so someone who trusts it would
spray healthy plants. Its confidence doesn't help: even when it is at least 95% sure, it is right only 44% of
the time in the field.

</details>

## Limitations

- **Not a tool to farm with.** About 7 of 10 answers on field photos would be wrong. Don't decide what to spray with it: ask your local Krishi Vigyan Kendra.
- **It sees disease everywhere in the field:** it calls half of the healthy tomato leaves "late blight".
- **Its confidence doesn't help.** Even when it is at least 95% sure, it is right only 44% of the time in the field.
- **Four crops, 19 classes.** Shown any other plant, it still names one of these.

## Lessons learned

<details>
<summary><b>What we learned, and what we would do next</b></summary>

- **A high lab score can mean the model learned the lab.** The corn rust photos in PlantVillage have a black
  background. Our model is right on 99% of them *with the leaf painted over*. When we remove the black and
  keep every rust spot, it finds only 65%. In the field it finds fewer than 10%.
- **Look at what the model looks at.** Accuracy didn't show this problem. Six Grad-CAM pictures did: on the
  rust photo, the heat was on the empty background.
- **A random split would have cheated.** The photographers took about four photos of every leaf. With a random
  split, 98% of the test leaves would also have been in the training set.
- **A perceptual hash is not enough to find such leaks.** It finds copies. Two photos of one leaf, turned a
  little, mostly get past it. The authors' list of leaves did the real work.
- **Pre-trained features travel better.** In the lab the scratch CNN beats the frozen MobileNetV3. In the
  field it loses to it.

**What we would do next:** train on photos from real fields, or first put random backgrounds behind the
training leaves, so that the background can't give the answer away.

</details>

## Data and licence

| Dataset | Licence | Used for | Photos used |
|---|---|---|---|
| [mohanty/PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) by Mohanty, Hughes and Salathé (2016) | CC BY-SA 3.0, share-alike (checked 2026-12-16) | Training and lab test | 25,915 of the 26,639 of our four crops |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) by Singh and others (2020) | CC BY 4.0 (in its own repo, checked 2026-12-17) | Field test only | 1,380 of 1,474 |

<details>
<summary><b>How we prepared and checked the data</b></summary>

**PlantVillage.** Corn, bell pepper, potato and tomato, 19 classes. Every leaf was picked and photographed on a
plain background. The split is stratified, fixed with a seed and committed in
[`data/splits.csv.gz`](data/splits.csv.gz):

| Split | Photos | How it was made |
|---|---|---|
| Train | 17,576 | |
| Validation | 4,104 | 15% of every class, whole leaves only |
| Test | 4,235 | 15% of every class, whole leaves only |
| Left out: near-duplicates | 143 | a perceptual hash says they look almost the same as a held-out photo |
| Left out: neighbours | 581 | taken within 5 camera numbers of a held-out photo, and we don't know which leaf they show |

The authors' list says which photos show the same leaf, but it doesn't know 40% of ours, among them all the corn.
There we keep blocks of 40 camera numbers together. That is a good guess, not a guarantee.

**PlantDoc.** Photos from real fields, collected from the internet. We **never train or tune on it**, and because
the photos belong to many people, they stay in `data/raw/` and no notebook shows one. It has 15 of our classes
in useful numbers. We left out 94 photos: copies, and photos that are in the set twice with two different
diseases.

Raw files go in `data/raw/`, which git ignores. The code is MIT. The example photos in
[`app/examples`](app/examples/README.md) are from PlantVillage and keep its licence, and so do the weights.

</details>

The code is under the [MIT License](../LICENSE). The published weights are under CC BY-SA 3.0.

## Run locally

From this folder, with the virtual environment active:

```powershell
pip install -e .. -r requirements.txt
pytest                             # fast tests, no weights needed
python app/app.py                  # Gradio app at http://localhost:7860, loads the model from the Hub
python -m src.data                 # download both datasets (3 GB), only needed for the notebooks
```

<details>
<summary><b>More on running it and publishing a new version</b></summary>

The public demo is the static page in [`web/`](web). It runs the same model in the visitor's browser, so the
photo is never uploaded. A Gradio Space would need a paid plan. To publish a new version, follow
[CONTRIBUTING.md](../CONTRIBUTING.md#publishing) for the weights, then:

```powershell
python -m src.export_onnx outputs/fasal-doctor-efficientnet-b0   # the model for the browser
hf upload ai-journey-india/fasal-doctor-efficientnet-b0 outputs/fasal-doctor-efficientnet-b0/model.onnx model.onnx

Remove-Item build/space -Recurse -Force -ErrorAction SilentlyContinue
New-Item build/space -ItemType Directory -Force | Out-Null
Copy-Item web/* build/space
Copy-Item app/examples build/space -Recurse
hf upload ai-journey-india/fasal-doctor build/space . --repo-type space
```

Set the version tag *after* both uploads, and then in `VERSION` at the top of `web/app.js` and in
`src/settings.py`. To roll back, set those two to the last good tag.

</details>

## Project structure

```text
02-fasal-doctor/
├── app/                      # the same demo as a local Gradio app
├── data/                     # splits, labels and small tables
├── notebooks/                # baseline, challenger and shared evaluation
├── src/                      # model code shared by the notebooks and the app
├── tests/                    # fast tests
├── web/                      # the public demo, a static page
├── MODEL_CARD.md             # model card on the Hub
├── MODEL_CARD_SCRATCH.md     # model card on the Hub
├── README.md                 # this page
├── requirements.txt          # pinned dependencies
└── screenshot.png            # the picture above
```

## Team

| Part | Built by |
|---|---|
| Baseline and demo | [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) |
| Challenger, evaluation and write-up | [Raj Patil](https://github.com/rajpatil1390) |

Built as a pair: one shared notebook compares both models, and every change is reviewed by the other person in a pull request. [How we work](../CONTRIBUTING.md).

## Credits

- **Datasets:** PlantVillage by Mohanty, Hughes and Salathé (2016), CC BY-SA 3.0; PlantDoc by Singh and others (2020), CC BY 4.0.
- **Base model:** EfficientNet-B0 with ImageNet weights, from [timm](https://huggingface.co/timm/efficientnet_b0.ra_in1k).
- **Curriculum:** Microsoft's [AI-For-Beginners](https://github.com/microsoft/AI-For-Beginners) (MIT). Lessons behind this project: 07 ConvNets · 08 Transfer learning.
