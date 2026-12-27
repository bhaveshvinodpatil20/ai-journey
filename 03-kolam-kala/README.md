# 03 · Kolam Kala: generating kolam patterns

> Draws new kolams: lines that wind around a grid of dots, close into loops, and look the same after a quarter turn.

[![Live demo: Hugging Face Space](https://img.shields.io/badge/Live_demo-Hugging_Face_Space-2ea44f?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/ai-journey-india/kolam-kala)
[![Model: VAE](https://img.shields.io/badge/Model-VAE-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/ai-journey-india/kolam-kala-vae)
[![Model: DCGAN](https://img.shields.io/badge/Model-DCGAN-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/ai-journey-india/kolam-kala-dcgan)
[![CI](https://github.com/bhaveshvinodpatil20/ai-journey/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/bhaveshvinodpatil20/ai-journey/actions/workflows/ci.yml)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-blue)](../LICENSE)
[![Weights: MIT](https://img.shields.io/badge/Weights-MIT-lightgrey)](#data-and-licence)

**▶ [Try the live demo](https://huggingface.co/spaces/ai-journey-india/kolam-kala)** · version `v0.1.0`, published · part of [ai-journey](../README.md)

[![Kolam Kala: a new kolam drawn by the VAE in the browser](screenshot.png)](https://huggingface.co/spaces/ai-journey-india/kolam-kala)

*The live demo: a kolam drawn by the VAE.*

## Highlights

- **570 against 20:** of 1,000 drawings each, that many were valid, different *and* new from the VAE and from the GAN.
- **Every drawing is checked against the rules,** so mode collapse can't hide. After four epochs nearly every GAN drawing was valid, and they were all the same kolam.
- **We tested the metric too.** Cutting a line in every kolam breaks all of them, and KID hardly moved (0.2). A harmless blur gave 76.

## How it works

```mermaid
flowchart LR
    G["Our generator<br/>18,000 kolams by rule"] --> V["VAE<br/>32 numbers per kolam"]
    G --> A["DCGAN<br/>generator against discriminator"]
    V --> S["1,000 drawings each"]
    A --> S
    S --> C["Check every rule:<br/>dots, closed loops, symmetry"]
    C --> D["Count: valid, different, new"]
    D --> W["The VAE is the first choice<br/>in the browser demo"]
```

<details>
<summary><b>Two models, one evaluation: baseline against challenger</b></summary>

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Raj | Bhavesh |
| **Idea** | a convolutional VAE: squeeze a kolam into 32 numbers and draw it again | a DCGAN: a generator and a discriminator play against each other |
| **Notebook** | [01_vae.ipynb](notebooks/01_vae.ipynb) | [02_dcgan.ipynb](notebooks/02_dcgan.ipynb) |

Both models meet in one shared notebook, [03_evaluation.ipynb](notebooks/03_evaluation.ipynb): 1,000 random samples each,
same checks, same machine.



**Not done:** the stretch goal, a small diffusion model on Colab.

</details>

<details>
<summary><b>About kolam</b></summary>

Kolam (கோலம்) is a floor art of Tamil Nadu. Every morning, mostly women sweep the doorstep and draw a fresh pattern on it
by hand, with rice flour running between thumb and finger. In the month of Margazhi, from mid-December to mid-January, and
at Pongal the kolams are at their largest. By evening, feet, wind and ants have carried them away, and the next morning
there is a new one. Related arts live in many parts of India, such as muggu, rangoli and alpona.

We work with one kind, the **sikku** or **kambi kolam**: first a grid of dots, the *pulli*, and then looped lines around
them. Mathematicians have studied it for decades, for example
[Shojiro Nagata in the journal *Forma*](https://www.jstage.jst.go.jp/article/forma/30/1/30_9/_article/-char/en).

**This project celebrates the art. It doesn't replace the artists.** Our models have never seen a kolam that a person drew.
They learned from simple patterns that our own program draws by rule, and they know nothing of the skill, the occasion or
the meaning. Please don't pass their pictures off as hand-made work. If you want to see the real thing, look for the kolams
in Mylapore, Chennai, during Margazhi.

</details>

## Results

![Three rows of eight kolams: real ones, the VAE, the GAN](assets/samples.png)

*Top: real kolams from our generator. Middle: the VAE. Bottom: the GAN. The first eight of each, nothing picked.*

Each model drew 1,000 kolams from random numbers, measured in [03_evaluation.ipynb](notebooks/03_evaluation.ipynb) on one
laptop. We wrote the rules of the training data ourselves, so we can check every single drawing against them.

| | Real test kolams | Baseline: VAE | Challenger: DCGAN |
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
| Parameters used for drawing |  | **824,257** | 1,099,201 |
| Browser file |  | **1.7 MB** | 2.2 MB |
| CPU latency, p95 |  | 1 ms | 1 ms |

<details>
<summary><b>How to read this, which one ships and why, and where it goes wrong</b></summary>

**Valid** means that a drawing follows all three rules without a single mistake. We fixed this definition before we trained a
model. "Chance" and "fresh" are 1,000 new random kolams from our generator: that is what a perfect model would reach.

**Which one ships, and why:** the VAE. It gives 570 kolams that are valid, different and new, against 20 from the GAN. The
page offers both, so that you can compare them, and it starts with the VAE.

**How the two fail:** the VAE can't always decide, and then draws half a crossing or half a corner. The GAN always decides, so
its lines are cleaner, but the four sides of its kolam often don't match. It also draws the same few kolams again and again.

</details>

## Limitations

- **The models have never seen a kolam that a person drew.** They learned from simple patterns that our own program draws by rule. Please don't pass their pictures off as hand-made work.
- **Not every drawing is correct:** 60.7% of the VAE's and 14.0% of the GAN's follow every rule.
- **Each model was trained once.** One run says little about a GAN.
- **The rules check geometry, not beauty.** Nobody who draws kolams has judged them yet.

## Lessons learned

<details>
<summary><b>What we learned, and what we would do next</b></summary>

- **"Valid" is not enough.** After four epochs nearly every drawing of our GAN followed every rule. They were all the same
  kolam. Only counting the different ones showed the mode collapse.
- **A VAE can find the structure by itself.** A square kolam has exactly 21 free choices between "cross" and "turn back". The
  VAE was allowed 32 numbers, and it uses exactly 21 of them. Nobody told it.
- **A discriminator can't teach what it can't see.** In the DCGAN paper's version nothing compares two opposite corners, so our
  generator never learned the symmetry. Showing the discriminator every picture with its quarter turns helped a lot.
- **Popular metrics can look at the wrong thing.** We cut a line in every test kolam, so that none was valid, and KID hardly
  moved (0.2). A little blur, which breaks nothing, gave 76. KID comes from a network that learned from photos.
- **"Is it copied?" needs a comparison.** 6% of the VAE's valid kolams are in the training set. That sounds like copying until
  you know that fresh random kolams are in there 8% of the time.
- **Check the space before you train.** Our first rules allowed so few kolams that half of all fresh ones were already in the
  training set. No model could have drawn anything new.

**What we would do next:** train several GANs with different seeds, because one run says little, and try a small diffusion
model. And we would like to ask someone who draws kolams what they think of these.

</details>

## Data and licence

| Dataset | Licence | Used for | Kolams used |
|---|---|---|---|
| Our own generated kolams, [`src/kolam_gen.py`](src/kolam_gen.py) | Ours (MIT) | Training, validation and test | 18,000 + 1,000 + 1,000 |

<details>
<summary><b>How we prepared and checked the data</b></summary>

**The rule.** Put a square cell around every dot. Where two cells touch, the lines either **cross** and go on, or **turn
back** and stay around their own dot. At the border they always turn back. So no line can ever end, and every choice gives
closed loops. We make the choices at random, but so that a quarter turn changes nothing.

- 7 x 7 dots, 64 x 64 pixels, in three shapes: square, without its four corner dots, and octagon.
- At least two thirds of the dots hang together, so that a kolam isn't just a field of single circles.
- **No two kolams are the same**, not even turned or mirrored. So no test kolam can hide in the training set.
- About 350,000 different kolams follow these rules, and we train on 18,000 of them. There is plenty of room for new ones.

The pictures go to `data/generated/`, which git ignores. Anyone can draw the same ones again: the seed and all settings are in
[`data/generator_settings.json`](data/generator_settings.json), with a fingerprint to compare.

</details>

The code is under the [MIT License](../LICENSE). The published weights are under MIT.

## Run locally

From this folder, with the virtual environment active:

```powershell
pip install -e .. -r requirements.txt
python -m src.kolam_gen            # draw the 20,000 kolams, about 10 seconds
pytest                             # fast tests, no weights needed
python -m http.server -d app 8000  # the demo at http://localhost:8000
```

<details>
<summary><b>More on running it and publishing a new version</b></summary>

In this project the demo is only the static page in [`app/`](app). There is no Gradio app: both models are small enough to
draw in the visitor's browser. To publish a new version, follow [CONTRIBUTING.md](../CONTRIBUTING.md#publishing) for the
weights, then:

```powershell
python -m src.export_onnx          # both models for the browser
hf upload ai-journey-india/kolam-kala-vae outputs/kolam-kala-vae/model.onnx model.onnx
hf upload ai-journey-india/kolam-kala-dcgan outputs/kolam-kala-dcgan/model.onnx model.onnx
hf upload ai-journey-india/kolam-kala app . --repo-type space
```

Set the version tag *after* all uploads, and then in `VERSION` at the top of `app/app.js`. To roll back, set it to the last
good tag.

</details>

## Project structure

```text
03-kolam-kala/
├── app/                      # the public demo, a static page
├── assets/                   # pictures for this page
├── data/                     # splits, labels and small tables
├── notebooks/                # baseline, challenger and shared evaluation
├── src/                      # model code shared by the notebooks and the app
├── tests/                    # fast tests
├── MODEL_CARD_DCGAN.md       # model card on the Hub
├── MODEL_CARD_VAE.md         # model card on the Hub
├── README.md                 # this page
├── requirements.txt          # pinned dependencies
└── screenshot.png            # the picture above
```

## Team

| Part | Built by |
|---|---|
| Baseline and demo | [Raj Patil](https://github.com/rajpatil1390) |
| Challenger, evaluation and write-up | [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) |

Built as a pair: one shared notebook compares both models, and every change is reviewed by the other person in a pull request. [How we work](../CONTRIBUTING.md).

## Credits

- **Data:** generated by our own program. The art of kolam belongs to the people of Tamil Nadu who draw it every morning.
- **Curriculum:** Microsoft's [AI-For-Beginners](https://github.com/microsoft/AI-For-Beginners) (MIT). Lessons behind this project: 09 Autoencoders and VAEs · 10 GANs.
