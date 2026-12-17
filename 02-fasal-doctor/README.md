# 02 · Fasal Doctor: crop disease from a leaf photo

Names the most likely disease on one leaf of corn, bell pepper, potato or tomato, in English and Hindi,
and shows where the model looked.

**Status:** published, `v0.1.0` · **Demo:** [try it](https://huggingface.co/spaces/ai-journey-india/fasal-doctor) · **Models:** [EfficientNet-B0](https://huggingface.co/ai-journey-india/fasal-doctor-efficientnet-b0), [scratch CNN](https://huggingface.co/ai-journey-india/fasal-doctor-scratch-cnn)

**Baseline and demo app:** Bhavesh · **Challenger, evaluation and README:** Raj

> **The main lesson:** our best model is right on **98.6%** of lab photos and on **28.8%** of photos from
> real fields. Don't decide what to spray with it. Ask your local Krishi Vigyan Kendra.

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

**Which one ships, and why:** EfficientNet-B0. It is the best of the three in both tests. It ships as a
lesson with a warning on it, not as a tool to farm with.

**What the gap means for the farmer:** about 7 of 10 answers would be wrong. In the field the model sees
disease everywhere: it calls half of the healthy tomato leaves "late blight", so someone who trusts it would
spray healthy plants. Its confidence doesn't help: even when it is at least 95% sure, it is right only 44% of
the time in the field.

## What we learned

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

## Baseline vs Challenger

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Bhavesh | Raj |
| **Idea** | a small CNN trained from scratch, at 128 px | EfficientNet-B0 with ImageNet weights, at 224 px: first only a new head, then the last three blocks with a lower learning rate |
| **Also does** | demo app | Grad-CAM, evaluation and this README |
| **Notebook** | [01_cnn_from_scratch.ipynb](notebooks/01_cnn_from_scratch.ipynb) | [02_transfer_learning.ipynb](notebooks/02_transfer_learning.ipynb) |

Both models meet in one shared notebook, [03_evaluation.ipynb](notebooks/03_evaluation.ipynb): same photos,
same metrics, same machine, and the same training loop before that. A frozen MobileNetV3-Large with a new last
layer is an extra row, for comparison only.

Lessons behind it: 07 ConvNets · 08 Transfer learning.

## Data

| Dataset | Licence | Used for | Photos used |
|---|---|---|---|
| [mohanty/PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) by Mohanty, Hughes and Salathé (2016) | CC BY-SA 3.0, share-alike (checked 2026-12-16) | Training and lab test | 25,915 of the 26,639 of our four crops |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) by Singh and others (2020) | CC BY 4.0 (in its own repo, checked 2026-12-17) | Field test only | 1,380 of 1,474 |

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

## Run it

From this folder, with the virtual environment active:

```powershell
pip install -e .. -r requirements.txt
pytest                             # fast tests, no weights needed
python app/app.py                  # Gradio app at http://localhost:7860, loads the model from the Hub
python -m src.data                 # download both datasets (3 GB), only needed for the notebooks
```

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

## Teach-back

Each of us explains the part the **other** person built, in our own words and without notes. If it
doesn't make sense yet, we go through the code together and write it again.

### Raj explains the CNN from scratch

> **Draft: rewrite in your own words.** Raj still has to do this without notes.

A photo is a grid of numbers. The CNN slides a small window, 3 x 3 pixels, over the whole grid and asks one
question everywhere, for example "is there a dark dot here?" That question is a filter, and the nine numbers in it
are learned, not written by us. The answers make a new picture that shows where the pattern was found. Because the
same filter goes everywhere, a spot is found in any corner of the leaf.

After two rounds of filters, pooling keeps only the strongest answer in each 2 x 2 square. The picture shrinks, so
the next filters see a bigger piece of the leaf: first edges, then spots, then patterns of many spots. We do this
four times, until only 8 x 8 squares are left, but with 256 different patterns in each. Then we take the average of
each pattern, and one last layer turns the 256 averages into 19 scores.

Batch norm sits between the steps. It pulls the numbers back to a normal size after every layer, so that the next
layer doesn't have to keep adjusting. Dropout hides some of the 256 averages during training, so that the network
can't lean on only one of them.

It starts with random filters, so everything it knows comes from our photos. That is also its weakness: it has only
ever seen leaves on a plain table, and in a real field it is nearly lost.

### Bhavesh explains transfer learning and Grad-CAM

> **Draft: rewrite in your own words.** Bhavesh still has to do this without notes.

Someone who already knows many plants learns a new leaf disease faster than someone who has never looked at a
plant. EfficientNet-B0 has already looked at 1.2 million photos of all kinds of things, so it knows edges, textures
and shapes. We don't teach it those again.

First we freeze it and train only a new last layer. That layer starts with random numbers, and if the rest could
move too, its first bad guesses would spoil what the network already knows. After two epochs the last layer makes
sense. Then we release the last three blocks and train on, but with smaller steps, because we want to adjust them,
not start again. On validation, mistakes went from 9% to about 1%.

Grad-CAM asks the network: "which part of the photo made you say this?" The last convolution gives 1280 small maps
of 7 x 7 squares, and each one shows where one pattern was found. For every map we ask how much the score would rise
if that map were a little stronger. Maps that matter get a large weight. We add them all up with those weights, and
the bright squares show where the evidence was.

It is worth doing even when the answer is right. On the corn rust photo the network was 100% sure and correct, and
the bright squares were on the black background.
