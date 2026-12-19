# 04 · Sadak Suraksha: potholes and road damage

Finds potholes and three kinds of crack in a road photo, draws a box around each, and names them in English and Hindi.

**Status:** published, `v0.1.0` · **Demo:** [try it](https://huggingface.co/spaces/ai-journey-india/sadak-suraksha) · **Models:** [SSDLite](https://huggingface.co/ai-journey-india/sadak-suraksha-ssdlite), [RT-DETRv2](https://huggingface.co/ai-journey-india/sadak-suraksha-rtdetr)

**Baseline and demo page:** Bhavesh · **Challenger, evaluation and README:** Raj

> **The main lesson:** the large model is far better in five countries, and no better in India, the one we built it for. And
> neither is ready for real work: on Indian roads both find only about **one in five** damages.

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

## What we learned

- **Check the labels of a copy against the paper.** The handy copy of our dataset had no real potholes in it at all (see
  [Data](#data)). The training would have run without an error, and the demo would have shown people repaired patches.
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

## Baseline vs Challenger

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Bhavesh | Raj |
| **Idea** | SSDLite with a MobileNetV3 backbone, at 320 px: thousands of fixed boxes (anchors), then a rule that deletes repeats | RT-DETRv2 with an R18 backbone, at 512 px: a transformer that answers with one finished list, without anchors or that rule |
| **Also does** | demo page | evaluation and this README |
| **Notebook** | [01_ssdlite.ipynb](notebooks/01_ssdlite.ipynb) | [02_rtdetr.ipynb](notebooks/02_rtdetr.ipynb) |

Both models meet in one shared notebook, [03_evaluation.ipynb](notebooks/03_evaluation.ipynb): same photos, same metric,
same machine. They also trained on the same photos with the same random changes, and both started from weights that know
the 80 things in COCO.

Both detectors have permissive licences. [ADR 0001](../docs/adr/0001-detectors-with-permissive-licences.md) explains why
that ruled out the popular YOLO package, and what we gain and pay with each of the two.

Lessons behind it: 06 Intro to computer vision · 11 Object detection. **Segmentation (lesson 12) is skipped:** the dataset
has boxes but no masks.

## Data

| Dataset | Licence | Used for | Photos used |
|---|---|---|---|
| [RDD2022](https://doi.org/10.6084/m9.figshare.21431547) by Arya, Maeda, Ghosh, Toshniwal and Sekimoto (2022), [arXiv:2209.08538](https://arxiv.org/abs/2209.08538) | CC BY-SA 4.0, share-alike ([stated by the authors](https://github.com/sekilab/RoadDamageDetector#license), checked 2026-12-19) | Training and test | 36,852 of 38,385 |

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

## Run it

From this folder, with the virtual environment active:

```powershell
pip install -e .. -r requirements.txt
pytest                             # fast tests, no weights or photos needed
python -m src.data                 # download and unpack the photos (13.3 GB), only for the notebooks
python -m http.server -d app 8000  # the demo at http://localhost:8000
```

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

## Teach-back

Each of us explains the part the **other** person built, in our own words and without notes. If it
doesn't make sense yet, we go through the code together and write it again.

### Raj explains SSD and its anchors

> **Draft: rewrite in your own words.** Raj still has to do this without notes.

Imagine a form with 3,234 questions, and for every photo you must fill in all of them. Question 1 reads: "Look at this
small square in the top left corner. Is there a pothole in it? A crack? Or just road? And if there is something, how
should I move the square so that it fits?" Question 2 asks the same about a flat box at the same place, and so on over
the whole photo. Those fixed boxes are the anchors.

That is how a network with a fixed number of outputs can find two potholes or none. The answer is "just road" nearly
every time. Six grids share the work: the fine one, 20 x 20 cells, looks after small things, the coarse ones after large
things.

For training we need to know which question a real pothole belongs to. We measure the IoU: the area that both boxes
share, divided by the area that they cover together. From 0.5 on, an anchor is responsible. If no anchor fits, the best
one has to do. So the shape of the anchors matters. The ones from torchvision were made for people and cars, and most of
our cracks fitted none of them. Bhavesh made them smaller and added very flat ones.

Nearly all questions have the answer "just road". If all of them counted, the network would learn to always say that. So
for each anchor with damage only the three most confusing road anchors count. On a road without damage that would be
three times zero, and Bhavesh had to fix that too.

At the end several anchors point at the same pothole. Non-maximum suppression keeps the surest box and deletes the others
that overlap it by more than half. That is a rule, not something the network learned, and it can go wrong when two
potholes lie close together.

### Bhavesh explains DETR

> **Draft: rewrite in your own words.** Bhavesh still has to do this without notes.

My SSD fills in a form with thousands of questions and then needs someone to delete the double answers. DETR works more
like a small team that walks along the road together and comes back with one list.

There are 300 people in that team, the queries. Each one looks at the photo, not everywhere, but at a few spots that they
choose themselves, and then looks again, three times in all. Between the looks they talk to each other. That is
attention: "I have the pothole on the left, look for something else." Most of them come back with nothing, and they say
so.

The trick is in the training. For every photo we make pairs: each real pothole gets exactly one query, so that the total
cost is as low as possible. The cost is high if the query says the wrong class or if its box is far away. The Hungarian
algorithm finds the best pairing. Everybody without a partner should have said "nothing". So if two queries report the
same pothole, one of them is punished, every time. After a while they stop doing it.

That is why DETR needs no anchors, because nobody tells it where to look, and no non-maximum suppression, because
double answers were already trained away. The order of the list doesn't matter either: it is a set.

It isn't free. The network is nine times as large as mine, and on a phone you feel that. The first DETR also needed
hundreds of epochs, because in the beginning the pairs change all the time. RT-DETR helps itself: it starts its queries
at the places that look most promising, and in training it also practises on real boxes that we have shaken a little. And
ours didn't start from zero: it already knew the 80 things in COCO.
