# 04 · Sadak Suraksha: potholes and road damage

> Finds potholes and three kinds of crack in a road photo, draws a box around each, and names them in English and Hindi.

[![Live demo: Hugging Face Space](https://img.shields.io/badge/Live_demo-Hugging_Face_Space-2ea44f?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/ai-journey-india/sadak-suraksha)
[![Model: SSDLite](https://img.shields.io/badge/Model-SSDLite-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/ai-journey-india/sadak-suraksha-ssdlite)
[![Model: RT-DETRv2](https://img.shields.io/badge/Model-RT--DETRv2-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/ai-journey-india/sadak-suraksha-rtdetr)
[![CI](https://github.com/bhaveshvinodpatil20/ai-journey/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/bhaveshvinodpatil20/ai-journey/actions/workflows/ci.yml)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-blue)](../LICENSE)
[![Weights: CC BY-SA 4.0](https://img.shields.io/badge/Weights-CC_BY--SA_4.0-lightgrey)](#data-and-licence)

**▶ [Try the live demo](https://huggingface.co/spaces/ai-journey-india/sadak-suraksha)** · version `v0.1.0`, published · part of [ai-journey](../README.md)

[![Sadak Suraksha: an Indian road photo with a box around an alligator crack](screenshot.png)](https://huggingface.co/spaces/ai-journey-india/sadak-suraksha)

*The live demo on one of its example photos, from RDD2022 (CC BY-SA 4.0).*

## Highlights

- **The small model holds its own in India:** mAP@0.5 of 0.208 against 0.179, at a ninth of the size. In five other countries the large one wins clearly, 0.427 to 0.297.
- **Bad labels caught before training.** A popular copy of the dataset had no real potholes in it, so we rebuilt from the authors' release.
- **1,533 near-duplicates removed,** and every score comes with the range where 95% of redrawn test sets fall.

> **The main lesson:** the large model is far better in five countries, and no better in India, the one we built it for. And
> neither is ready for real work: on Indian roads both find only about **one in five** damages.

## How it works

```mermaid
flowchart LR
    I["Road photo"] --> S["SSDLite, 320 px<br/>4.6 MB, first choice"]
    I --> R["RT-DETRv2, 512 px<br/>40.5 MB, second choice"]
    S --> B["Boxes with a name<br/>and a confidence"]
    R --> B
    B --> F["Confidence slider"]
    F --> O["Damage counted by kind,<br/>simple repair priority"]
```

<details>
<summary><b>Two models, one evaluation: baseline against challenger</b></summary>

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Bhavesh | Raj |
| **Idea** | SSDLite with a MobileNetV3 backbone, at 320 px: thousands of fixed boxes (anchors), then a rule that deletes repeats | RT-DETRv2 with an R18 backbone, at 512 px: a transformer that answers with one finished list, without anchors or that rule |
| **Notebook** | [01_ssdlite.ipynb](notebooks/01_ssdlite.ipynb) | [02_rtdetr.ipynb](notebooks/02_rtdetr.ipynb) |

Both models meet in one shared notebook, [03_evaluation.ipynb](notebooks/03_evaluation.ipynb): same photos, same metric,
same machine. They also trained on the same photos with the same random changes, and both started from weights that know
the 80 things in COCO.

Both detectors have permissive licences. [ADR 0001](../docs/adr/0001-detectors-with-permissive-licences.md) explains why
that ruled out the popular YOLO package, and what we gain and pay with each of the two.

</details>

## Results

Both models on the same test photos, measured in [03_evaluation.ipynb](notebooks/03_evaluation.ipynb) on one laptop (CPU: 8
cores, 16 threads).

| | Baseline: SSDLite | Challenger: RT-DETRv2 |
|---|---|---|
| **India**, mAP@0.5 | **0.208** (0.175 to 0.260) | 0.179 (0.162 to 0.204) |
| **India**, mAP@0.5:0.95 | **0.076** | 0.073 |
| **India**, mAP@0.5 without transverse cracks | **0.251** | 0.234 |
| **Other countries**, mAP@0.5 | 0.297 (0.279 to 0.313) | **0.427** (0.409 to 0.446) |
| **Other countries**, mAP@0.5:0.95 | 0.120 | **0.211** |
| Parameters | **2,248,100** | 20,077,024 |
| Weights | **9.2 MB** | 80.5 MB |
| Browser file | **4.6 MB** | 40.5 MB |
| CPU time for one photo: PyTorch, p95 | **62 ms** | 304 ms |
| CPU time for one photo: ONNX, median and p95 | **21 and 35 ms** | 154 and 176 ms |
| In a browser on the same laptop, about | **0.1 s** | 1.4 s |

**mAP@0.5** asks: was the damage found, with the right name and a box that overlaps the real one by half? **mAP@0.5:0.95** also
asks how well the box fits. In brackets: where 95% of the scores fall when we draw the test photos again at random.
In India SSDLite leads by 0.029, which could just be luck: the range for RT-DETRv2's lead goes from -0.079 to 0.001. In the
other countries RT-DETRv2 leads by 0.129 (0.115 to 0.145), far more than luck.

AP@0.5 for each class:

| | Longitudinal crack | Transverse crack | Alligator crack | Pothole |
|---|---|---|---|---|
| SSDLite, India | 0.089 | 0.079 * | **0.488** | 0.175 |
| RT-DETRv2, India | **0.119** | 0.013 * | 0.353 | **0.230** |
| SSDLite, other countries | 0.269 | 0.266 | 0.472 | 0.181 |
| RT-DETRv2, other countries | **0.459** | **0.452** | **0.507** | **0.288** |

\* Only 13 transverse cracks in the whole Indian test. Don't read anything into this column.

<details>
<summary><b>How to read this, which one ships and why, and where it goes wrong</b></summary>

At the confidence limit that worked best on the validation photos:

| India | SSDLite, from 25% | RT-DETRv2, from 45% |
|---|---|---|
| Boxes that are right | **55%** | 42% |
| Damage found | **22%** | 21% |
| Potholes found | 14% | **21%** |
| Clean photos with a false alarm | **4%** | 11% |

**Which one ships, and why:** SSDLite is the first choice on the page. The page is for Indian roads, the large model isn't
better there, and the small one is nine times smaller and five times faster. That matters on a phone. RT-DETRv2 is the second
choice on the same page, because it finds more potholes. For all six countries together it would win clearly.

**Where they fail:**

- **Small potholes.** Of the smallest fifth, less than 6% of the photo wide, SSDLite finds 7% and RT-DETRv2 14%. Of the
  largest fifth, both find only 25%.
- **Shadows, damp patches, worn lane lines and oil drops** are taken for damage. We looked at all 71 Indian photos without a
  label where RT-DETRv2 raised an alarm. By eye, about 22 were of this kind.
- **About 20 of those 71 show real damage** that nobody had labelled. So some false alarms are the label's mistake.
- **Boxes that fit badly** are more than half of all false alarms. Where the label has three boxes for one cracked area, the
  model often draws a single one.
- **Wet roads are untested.** Nearly all the Indian photos were taken on dry, sunny days.

</details>

## Limitations

- **Not ready for real work.** On Indian roads both models find only about one in five damages.
- **Small potholes get lost.** Of the smallest fifth, SSDLite finds 7% and RT-DETRv2 14%.
- **Shadows, damp patches, worn lane lines and oil drops** are taken for damage.
- **Wet roads are untested.** Nearly all the Indian photos were taken on dry, sunny days.
- **Only 13 transverse cracks** in the whole Indian test: don't read anything into that class.

## Lessons learned

<details>
<summary><b>What we learned, and what we would do next</b></summary>

- **Check the labels of a copy against the paper.** The handy copy of our dataset had no real potholes in it at all (see
  [Data](#data-and-licence)). The training would have run without an error, and the demo would have shown people repaired patches.
- **A good average can hide the number you need.** Over all countries RT-DETRv2 wins clearly. Only the India test showed that
  for our purpose it doesn't.
- **The domain shift again.** In [02](../02-fasal-doctor/README.md) the model had never seen a field photo, and fell from
  0.98 to 0.25. Here 17% of the training photos are Indian, and it still falls, from 0.43 to 0.18. Half of all training
  potholes come from India, and potholes lose the least. Only 6% of the longitudinal cracks do, and those lose the most.
- **But it isn't only about India.** RT-DETRv2 also scores just 0.20 in Norway and 0.21 in Czechia, against 0.55 in the United
  States. Norway has plenty of training data, but its very wide photos make the damage tiny.
- **Anchors have to fit the data.** With torchvision's anchors, 18% of our potholes had one that fits. With ours it is 43%.
- **Read the loss function.** torchvision's SSD learns exactly nothing from a photo without damage. We had to change that.

**What we would do next:** train once without India and once with India alone, to measure the shift properly. Then look at
photos in pieces instead of shrinking them, because small damage disappears. And ask an engineer to label a few hundred Indian
photos again.

</details>

## Data and licence

| Dataset | Licence | Used for | Photos used |
|---|---|---|---|
| [RDD2022](https://doi.org/10.6084/m9.figshare.21431547) by Arya, Maeda, Ghosh, Toshniwal and Sekimoto (2022), [arXiv:2209.08538](https://arxiv.org/abs/2209.08538) | CC BY-SA 4.0, share-alike ([stated by the authors](https://github.com/sekilab/RoadDamageDetector#license), checked 2026-12-19) | Training and test | 36,852 of 38,385 |

<details>
<summary><b>How we prepared and checked the data</b></summary>

Road photos from six countries, taken from cars, motorbikes, a drone and Google Street View. We use the labelled part and the
four classes of the authors' challenge.

> **Don't use the copy [dronefreak/RDD2022](https://huggingface.co/datasets/dronefreak/RDD2022) for potholes.** We had planned
> to (checked on 2026-12-19). Its three crack classes match the paper, but its "potholes" don't: Japan has 8,284 instead of
> 2,243, and India 1,372 instead of 3,187. The copy dropped class 4 as "other", and that was the pothole: 6,544 boxes, exactly
> the number in the paper. What it calls "pothole" are repaired patches, worn lines and the like. So we take the photos **and**
> the labels from the authors' own file.

**Boxes per country**, in all 38,385 labelled photos. They match the paper's table, except that we
left out one alligator crack in Japan whose box has no width:

| | Photos | Without damage | Longitudinal crack | Transverse crack | Alligator crack | Pothole |
|---|---|---|---|---|---|---|
| **India** | **7,706** | **4,483** | **1,555** | **68** | **2,021** | **3,187** |
| Japan | 10,506 | 2,606 | 4,049 | 3,979 | 6,198 | 2,243 |
| Czechia | 2,829 | 1,757 | 988 | 399 | 161 | 197 |
| Norway | 8,161 | 5,247 | 8,570 | 1,730 | 468 | 461 |
| United States | 4,805 | 0 | 6,750 | 3,295 | 834 | 135 |
| China, motorbike | 1,977 | 43 | 2,678 | 1,096 | 641 | 235 |
| China, drone | 2,401 | 482 | 1,426 | 1,263 | 293 | 86 |
| **All** | **38,385** | **14,618** | **26,016** | **11,830** | **10,616** | **6,544** |

India has nearly half of all potholes, but only 68 transverse cracks.

**The split** is fixed with a seed and committed in [`data/splits.csv.gz`](data/splits.csv.gz). Every country is split by
itself, and so that rare damage lands in every part:

| | Training | Validation | Test | Left out: near-duplicates |
|---|---|---|---|---|
| **India** | **5,639** | **759** | **1,155** | **153** |
| Japan | 7,790 | 1,040 | 1,576 | 100 |
| Czechia | 1,984 | 274 | 425 | 146 |
| Norway | 5,392 | 758 | 1,224 | 787 |
| United States | 3,585 | 479 | 720 | 21 |
| China, motorbike | 1,259 | 173 | 296 | 249 |
| China, drone | 1,733 | 230 | 361 | 77 |
| **All** | **27,382** | **3,713** | **5,757** | **1,533** |

**1,533 near-duplicates removed.** The cars drove the same roads several times. With the perceptual hash from
[02](../02-fasal-doctor/README.md), we took out every training or validation photo that looks almost the same as a
held-out one (at most 6 of 64 bits differ). The file numbers don't help, because the authors shuffled them. The hash finds
the same view, not the same place seen from a few metres further on. Some of those will still be on both sides, so on
roads that are really new expect a little less than our numbers.

For training we use every photo with damage, and enough clean roads to make up 20%: 21,455 photos.

Raw files go in `data/raw/`, which git ignores. The code is MIT. The example photos in [`app/examples`](app/examples/README.md)
and the photos in the notebooks are from RDD2022 and keep its licence, and so do the weights.

</details>

The code is under the [MIT License](../LICENSE). The published weights are under CC BY-SA 4.0.

## Run locally

From this folder, with the virtual environment active:

```powershell
pip install -e .. -r requirements.txt
pytest                             # fast tests, no weights or photos needed
python -m src.data                 # download and unpack the photos (13.3 GB), only for the notebooks
python -m http.server -d app 8000  # the demo at http://localhost:8000
```

<details>
<summary><b>More on running it and publishing a new version</b></summary>

Both models train on a laptop GPU with 4 GB: SSDLite in 33 minutes, RT-DETRv2 in 63.

The demo is only the static page in [`app/`](app). The models run in the visitor's browser, so a photo is never uploaded. To
publish a new version, follow [CONTRIBUTING.md](../CONTRIBUTING.md#publishing) for the weights, then:

```powershell
python -m src.export_onnx          # both models for the browser
hf upload ai-journey-india/sadak-suraksha-ssdlite outputs/sadak-suraksha-ssdlite/model.onnx model.onnx
hf upload ai-journey-india/sadak-suraksha-rtdetr outputs/sadak-suraksha-rtdetr/model.onnx model.onnx
hf upload ai-journey-india/sadak-suraksha app . --repo-type space --exclude "*.onnx"
```

Set the version tag *after* all uploads, and then in `VERSION` at the top of `app/app.js` and in `src/weights.py`. To roll
back, set those two to the last good tag.

</details>

## Project structure

```text
04-sadak-suraksha/
├── app/                      # the public demo, a static page
├── data/                     # splits, labels and small tables
├── notebooks/                # baseline, challenger and shared evaluation
├── src/                      # model code shared by the notebooks and the app
├── tests/                    # fast tests
├── MODEL_CARD_RTDETR.md      # model card on the Hub
├── MODEL_CARD_SSDLITE.md     # model card on the Hub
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

- **Dataset:** RDD2022 by Arya, Maeda, Ghosh, Toshniwal and Sekimoto (2022), CC BY-SA 4.0.
- **Base models:** torchvision's SSDLite with MobileNetV3, and [RT-DETRv2 R18](https://huggingface.co/PekingU/rtdetr_v2_r18vd).
- **Curriculum:** Microsoft's [AI-For-Beginners](https://github.com/microsoft/AI-For-Beginners) (MIT). Lessons behind this project: 06 Intro to computer vision · 11 Object detection. **Segmentation (lesson 12) is skipped:** the dataset has boxes but no masks.
