# 01 · Akshar: handwritten Devanagari characters

Reads one handwritten Devanagari consonant or digit and shows the three most likely answers.

**Status:** published, `v0.1.0` · **Demo:** [try it](https://huggingface.co/spaces/ai-journey-india/akshar) · **Models:** [CNN](https://huggingface.co/ai-journey-india/akshar-cnn), [MLP](https://huggingface.co/ai-journey-india/akshar-mlp-numpy)

**Baseline and demo app:** Raj · **Challenger, evaluation and README:** Bhavesh

## Customer brief

| | |
|---|---|
| **User persona** | A primary-school teacher (classes 1 to 3, about 40 children) who checks Devanagari handwriting practice sheets on their own phone |
| **Problem** | Checking every child's letters by hand takes hours each week, so feedback reaches the child days later |
| **What they do today** | Read each sheet with a red pen and circle the letters that can't be read. This is our assumption: we have not interviewed a teacher yet |
| **Constraints** | Hindi first; a low-end Android phone with 2-3 GB of RAM; weak or patchy internet; no children's names or photos may be stored |
| **Not in scope** | Vowels and matras (the dataset has none), whole words or sentences, giving marks, judging how neat a letter is |

## Success criteria

Agreed and committed **before** the first training run. If a target changes later, we say why in the
pull request.

| Criterion | How we measure it | Target |
|---|---|---|
| Baseline quality | accuracy of the NumPy MLP on the test split | at least 90% |
| Challenger quality | accuracy of the CNN on the test split | at least 98% |
| Shipped quality | macro-F1 over all 46 classes, test split | at least 0.98 |
| Golden set | mean score in `tests/golden` (50 images) | at least 0.94 |
| Speed | p95 latency of `/predict` on a CPU, one image | under 200 ms |
| Size | model file on disk | at most 5 MB |
| Phone | draw a letter in the Space on a phone-sized screen (375 px) and read the top 3 | works |
| Usefulness | people who finish the task without help | 4 of 5 |

## Baseline vs Challenger

| | Baseline | Challenger |
|---|---|---|
| **Owner** | Raj | Bhavesh |
| **Idea** | an MLP written from scratch in NumPy: our own forward pass, backpropagation and SGD | a small CNN in PyTorch, with augmentation |
| **Also does** | demo app | evaluation and this README |
| **Notebook** | [01_mlp_from_scratch.ipynb](notebooks/01_mlp_from_scratch.ipynb) | [02_cnn_pytorch.ipynb](notebooks/02_cnn_pytorch.ipynb) |

Both models meet in one shared notebook, [03_evaluation.ipynb](notebooks/03_evaluation.ipynb): same test
split, same metric, same machine.

The baseline uses no PyTorch and no autograd, as in lessons 03 and 04. Its gradients are checked numerically before training.

Lessons behind it: 03 Perceptron · 04 Own framework · 05 Frameworks · 07 ConvNets.

## Data

The UCI set by Shailesh Acharya and Prashnna Gyawali (2015, [doi:10.24432/C5XS53](https://doi.org/10.24432/C5XS53)) has 92,000 grayscale images: 36 consonants and 10 digits, but **no vowels**. Say so in the model card. Download it from UCI: the copies on the Hub are tagged `other` or have no licence. CC BY 4.0 asks us to credit the authors.

| Dataset | Licence | Used for | Rows used |
|---|---|---|---|
| [UCI Devanagari Handwritten Character Dataset](https://archive.ics.uci.edu/dataset/389/devanagari+handwritten+character+dataset) | CC BY 4.0 (on its UCI page, checked 2026-12-16) | Training and test | 91,987 of 92,000 |

`python -m src.data` downloads the images to `data/raw/`, which git ignores. The split is fixed and
committed in [`data/splits.csv.gz`](data/splits.csv.gz), so both models see exactly the same images:

| Split | Images | Per class | Where it comes from |
|---|---|---|---|
| Train | 68,987 | 1,487 to 1,500 | the authors' training set |
| Validation | 9,200 | 200 | drawn from the authors' training set, class by class, seed 42 |
| Test | 13,800 | 300 | the authors' own test set, untouched |
| Left out | 13 | 0 to 13 | training images that are exact copies of a validation or test image |

The set does not say who wrote which image, so the same person may appear in both training and test.

## Run it

From this folder, with the virtual environment active:

```powershell
pip install -e .. -r requirements.txt
python -m src.data                 # download the dataset (80 MB), only needed for the notebooks
pytest                             # fast tests, no weights needed
$env:MODEL_REPO = "ai-journey-india/akshar-cnn"
$env:MODEL_VERSION = "v0.1.0"
python app/app.py                  # Gradio app at http://localhost:7860
uvicorn api.main:app --reload      # API docs at http://localhost:8000/docs
```

The public demo is the static page in [`web/`](web). It runs the same CNN inside the browser. Docker, the
Space and rollback are in [DEPLOYMENT.md](DEPLOYMENT.md).

## Results

Both models on the same 13,800 test images, measured in
[03_evaluation.ipynb](notebooks/03_evaluation.ipynb) on a laptop CPU (8 cores, 16 threads).

| | Baseline: MLP in NumPy | Challenger: CNN in PyTorch |
|---|---|---|
| Test accuracy | 95.20% | **99.48%** |
| Macro-F1 over all 46 classes | 0.9520 | **0.9948** |
| Mistakes on 13,800 images | 663 | **72** |
| Worst class | ध, 89.3% | ब, 97.3% |
| Most common mix-up | ध read as थ, 14 of 300 | ब read as व, 6 of 300 |
| Golden set score | 0.94 | **1.00** |
| Parameters | 548,398 | **292,814** |
| Size | 2.19 MB | **1.18 MB** |
| CPU latency, p95, with preprocessing | **24.0 ms** | 29.6 ms |

**Which one ships, and why:** the CNN. It makes about nine times fewer mistakes with half the weights.
It is 6 ms slower, which nobody will notice. The MLP has to learn each stroke again for every position;
the CNN slides one small filter over the whole picture.

## Teach-back

Each of us explains the part the **other** person built, in our own words and without notes. If it
doesn't make sense yet, we go through the code together and write it again.

### Raj explains the CNN

> **Draft.** Raj still has to rewrite this without notes.

The MLP gets the picture as one long row of 1024 numbers, so it has no idea which pixels are next to
each other. If it learns a curve on the left, it has to learn the same curve again on the right.

The CNN looks through a small 3 x 3 window and slides it over the whole picture. One window is one
filter, and a filter looks for one thing, such as a vertical stroke. Because the same filter goes
everywhere, it finds the stroke wherever it is, and it needs few weights to do it.

After two rounds of filters we keep only the strongest answer in each 2 x 2 square. The picture gets
half as wide and half as high, so the next filters see a bigger part of the letter: first strokes, then
corners and loops, then pieces such as the knot of क. At the end we ask how strongly each of 128 pieces
showed up, and one last layer turns that into 46 scores.

We also turn, move and zoom every training picture a little, so it can't learn them by heart. We never
mirror them: a mirrored letter is not the same letter.

### Bhavesh explains backpropagation

> **Draft.** Bhavesh still has to rewrite this without notes.

The network makes a guess, and the loss says how bad the guess was. To get better, we need to know for
each of the 548,398 weights: if I make you a tiny bit bigger, does the loss go up or down?

Trying them one by one would take forever. Backpropagation gets all the answers in one walk from the end
to the start. At the end the blame is simple: the probability we gave minus the one we should have given.
A weight in the last layer gets blame in proportion to two things: how active its input was, and how
wrong its output was. Then we send the blame back through the same weights to the hidden layer. A hidden
unit that ReLU had switched off gets none, because it had no part in the guess. The first layer then
uses the same rule.

Each weight then takes a small step against its blame. Momentum keeps some of the last step's speed, so
that one odd batch doesn't throw us off course.

To be sure the formulas are right, we nudge a few weights by hand and compare. The largest gap was
0.000006.

### What we did not expect

- The gradient check first reported a gap of 0.06 although the gradients were right. One nudge had pushed
  a hidden unit across the corner of ReLU, where the slope is not defined. The check now skips those.
- Some of the CNN's "mistakes" look like wrong labels in the dataset: three त्र images look like ब.

## Deployment report

The criteria are the ones we committed before training. None was changed.

| Criterion | Target | Result | Met? |
|---|---|---|---|
| Baseline quality | at least 90% | 95.20% | yes |
| Challenger quality | at least 98% | 99.48% | yes |
| Shipped quality, macro-F1 | at least 0.98 | 0.9948 | yes |
| Golden set | at least 0.94 | 1.00 | yes |
| Speed, p95 of `/predict` on a CPU | under 200 ms | 32 ms on our laptop | yes |
| Size | at most 5 MB | 1.18 MB | yes |
| Phone | the Space works on a 375 px screen | draw, read and clear work in the live Space on an emulated 375 px screen; not tried on a real phone | yes |
| Usefulness | 4 of 5 people finish without help | not tested with anyone | **no** |

- **Changed on the way:** the public demo is a static page, not a Gradio Space, because Hugging Face now
  asks for a paid plan to host Gradio. The same CNN runs in the visitor's browser: on 2,300 test images it
  gave the same answer as the Python code every time. We gain privacy and lose the feedback button, which
  now exists only in the local Gradio app.
- **Gaps:**
  - We don't know how fast it is on a low-end Android phone. On our laptop the page takes 60 to 90 ms.
  - No teacher has tried it, and the customer brief is still our own guess.
  - It has never been measured on phone photos of children's sheets. The test images are clean scans,
    and the same writers may be in both training and test. Expect a lower score in a classroom.
  - It does not know vowels or matras, but it answers anyway when it sees one.
  - Below 95% confidence the demo asks the teacher to check by eye. On the test split that catches 59 of
    the 72 mistakes; the other 13 look certain and are wrong.
  - The golden labels still need a check by both of us.
- **Found while testing the demo:** the sketchpad opened without a brush, so the first stroke did
  nothing, and again after Clear. Gradio also kept every picture in a temporary folder. Both are fixed.
  The browser version cut 12 of 2,300 letters one pixel differently until we compared it with Python.
- **Next steps:** try it on a cheap Android phone; watch five people use it, a teacher among them;
  collect about 200 phone photos, with consent, as a second test set; then add the vowels.

## Customer conversation

How we would explain this to a client who isn't technical, in about two minutes.

> You told us that checking handwriting takes hours every week. This tool helps with one small part of
> that. You show it one letter, drawn on the screen or photographed up close, and it tells you which
> letter it sees, with its second and third guess.
>
> How good is it? We tested it on almost fourteen thousand letters it had never seen. It read about 199
> out of every 200 correctly. But those were clean scans. Your photos will have shadows, ruled lines and
> faint pencil, so please expect more mistakes. We don't know yet how many more, and we would like to
> find out together with you.
>
> Its mistakes are the ones you would expect: ब and व, or ध and घ. When it is unsure, it says "please
> check this one by eye". Now and then it is wrong and sounds sure. So you always have the last word.
>
> There are things it can't do. It knows the consonants and the digits, but no vowels, no matras and no
> whole words. It can't tell you whether a letter is neat. And please don't use it to give marks: a child
> should never lose a point because a computer misread a letter.
>
> We take privacy seriously. The work happens on your own phone. The picture is never sent to us, and we
> keep nothing. Still, photograph only the letter, never a face or a name.
>
> What we need from you: twenty minutes to watch you try it, and, if the parents agree, some photos of
> real practice sheets. That is what will make it better.
