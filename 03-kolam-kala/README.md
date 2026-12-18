# 03 · Kolam Kala: generating kolam patterns

Draws new kolams: lines that wind around a grid of dots, close into loops, and look the same after a quarter turn.

**Status:** published, `v0.1.0` · **Demo:** [try it](https://huggingface.co/spaces/ai-journey-india/kolam-kala) · **Models:** [DCGAN](https://huggingface.co/ai-journey-india/kolam-kala-dcgan), [VAE](https://huggingface.co/ai-journey-india/kolam-kala-vae)

**Baseline and demo app:** Raj · **Challenger, evaluation and README:** Bhavesh

![Three rows of eight kolams](assets/samples.png)

*Top: real kolams from our generator. Middle: the VAE. Bottom: the GAN. The first eight of each, nothing picked.*

## About kolam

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

## Results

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

**Valid** means that a drawing follows all three rules without a single mistake. We fixed this definition before we trained a
model. "Chance" and "fresh" are 1,000 new random kolams from our generator: that is what a perfect model would reach.

**Which one ships, and why:** the VAE. It gives 570 kolams that are valid, different and new, against 20 from the GAN. The
page offers both, so that you can compare them, and it starts with the VAE.

**How the two fail:** the VAE can't always decide, and then draws half a crossing or half a corner. The GAN always decides, so
its lines are cleaner, but the four sides of its kolam often don't match. It also draws the same few kolams again and again.

## What we learned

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

## Baseline vs Challenger

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Raj | Bhavesh |
| **Idea** | a convolutional VAE: squeeze a kolam into 32 numbers and draw it again | a DCGAN: a generator and a discriminator play against each other |
| **Also does** | data generator and demo page | rule checks, evaluation and this README |
| **Notebook** | [01_vae.ipynb](notebooks/01_vae.ipynb) | [02_dcgan.ipynb](notebooks/02_dcgan.ipynb) |

Both models meet in one shared notebook, [03_evaluation.ipynb](notebooks/03_evaluation.ipynb): 1,000 random samples each,
same checks, same machine.

Lessons behind it: 09 Autoencoders and VAEs · 10 GANs.

**Not done:** the stretch goal, a small diffusion model on Colab.

## Data

| Dataset | Licence | Used for | Kolams used |
|---|---|---|---|
| Our own generated kolams, [`src/kolam_gen.py`](src/kolam_gen.py) | Ours (MIT) | Training, validation and test | 18,000 + 1,000 + 1,000 |

**The rule.** Put a square cell around every dot. Where two cells touch, the lines either **cross** and go on, or **turn
back** and stay around their own dot. At the border they always turn back. So no line can ever end, and every choice gives
closed loops. We make the choices at random, but so that a quarter turn changes nothing.

- 7 x 7 dots, 64 x 64 pixels, in three shapes: square, without its four corner dots, and octagon.
- At least two thirds of the dots hang together, so that a kolam isn't just a field of single circles.
- **No two kolams are the same**, not even turned or mirrored. So no test kolam can hide in the training set.
- About 350,000 different kolams follow these rules, and we train on 18,000 of them. There is plenty of room for new ones.

The pictures go to `data/generated/`, which git ignores. Anyone can draw the same ones again: the seed and all settings are in
[`data/generator_settings.json`](data/generator_settings.json), with a fingerprint to compare.

## Run it

From this folder, with the virtual environment active:

```powershell
pip install -e .. -r requirements.txt
python -m src.kolam_gen            # draw the 20,000 kolams, about 10 seconds
pytest                             # fast tests, no weights needed
python -m http.server -d app 8000  # the demo at http://localhost:8000
```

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

## Teach-back

Each of us explains the part the **other** person built, in our own words and without notes. If it
doesn't make sense yet, we go through the code together and write it again.

### Raj explains the GAN

> **Draft: rewrite in your own words.** Raj still has to do this without notes.

A GAN is a game between a forger and an inspector. The forger, our generator, takes 100 random numbers and draws a
kolam. The inspector, the discriminator, gets real kolams and forged ones and has to say which is which. After every
round both learn from their mistakes.

The forger never sees a real kolam. All he gets is the inspector's verdict, but a detailed one: through the gradient
he learns which pixels gave him away. So the inspector is really his teacher, and that is why the inspector must not
be too good. If she is always sure, her answer is "wrong, wrong, wrong", and nobody can learn from that.

In normal training the loss goes down and we are happy. Here the two losses pull against each other. The loss can't
tell us whether the drawings are good. We have to look at them, or better, check them against rules.

The famous trap is mode collapse. The forger finds one kolam that gets past the inspector and draws it again and again.
Every single picture is fine, but ask for a thousand and you get the same one a thousand times. Ours did
that: after four epochs nearly every drawing was a correct kolam, and it was always the same one. Bhavesh then showed the
inspector how much the drawings of a batch differ, and every drawing with its quarter turns. That helped, but not
completely: of 1,000 drawings only 25 were correct and different.

### Bhavesh explains the VAE

> **Draft: rewrite in your own words.** Bhavesh still has to do this without notes.

Imagine describing a kolam to a friend on the phone, and the friend has to draw it. You can only say 32 numbers.
The encoder is the one who speaks, the decoder is the friend who draws. Nobody tells them what the numbers should
mean. They practise on 18,000 kolams until the drawings come out right, and on the way they agree on a language.

Our encoder doesn't say exact numbers. It says "about 1.3, give or take a little". The friend gets a number from
somewhere in that range and must still draw the right kolam. So numbers that are close have to mean kolams that are
alike. That is the trick that lets us invent new ones later.

The loss has two parts. The first one, reconstruction, asks: is the drawing the same as the original? The second
one, KL, asks: do you keep your numbers close to an ordinary bell curve around zero? Without the second part every
kolam would get its own far-away corner, with nothing in between. With it, the corners move together, and when we
roll 32 random numbers we nearly always land somewhere that the friend understands.

Rolling a random number has no gradient, so the network couldn't learn from it. The way out: roll first, then
multiply by the width and add the middle. Now the dice are only an input, and the width and the middle can learn.
That is the reparameterisation trick.

What I find beautiful: a square kolam has exactly 21 free choices between "cross" and "turn back". We never said that
to the network. It was allowed 32 numbers, and it uses exactly 21 of them.
