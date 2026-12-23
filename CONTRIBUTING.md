# Contributing

This is how the two of us, Raj and Bhavesh, work together in this repo.

## Baseline vs Challenger

Both of us work on every project.

- One person builds the **baseline** and the **demo app**.
- The other builds the **challenger**, the **evaluation** and the **README**.
- Both models meet in one shared notebook, `notebooks/evaluation.ipynb`: same test split, same metric,
  same machine. The numbers decide which model ships, not who built it.
- Roles rotate with every project.

| Project | Baseline + demo app | Challenger + evaluation + README |
|---|---|---|
| 01 Akshar | **Raj:** MLP from scratch in NumPy | **Bhavesh:** CNN in PyTorch, with augmentation |
| 02 Fasal Doctor | **Bhavesh:** small CNN trained from scratch | **Raj:** fine-tuned EfficientNet-B0 with Grad-CAM |
| 03 Kolam Kala | **Raj:** convolutional VAE | **Bhavesh:** DCGAN |
| 04 Sadak Suraksha | **Bhavesh:** SSDLite with MobileNetV3 | **Raj:** RT-DETRv2 with R18 |
| 05 Bhasha Bodh | **Raj:** TF-IDF + logistic regression → word embeddings → small GRU | **Bhavesh:** fine-tuned MuRIL |
| 06 Samvidhan Saathi | **Bhavesh:** BM25 that quotes the Article | **Raj:** e5 embeddings + small instruct model with citations |
| 07 Awaaz | **Raj:** Whisper tiny and base, as they are | **Bhavesh:** Whisper small with LoRA |
| 08 Dabbawala DQN | **Bhavesh:** nearest-stop rule → genetic algorithm → tabular Q-learning | **Raj:** Double DQN |
| 09 Kisan Mitra (capstone) | shared by component | shared by component |

A baseline with several steps counts as one track: every step goes in the evaluation, and the best one
meets the challenger. **Stretch goals** start only when the rest of the project is finished. The capstone
split is in [its README](09-kisan-mitra/README.md).

### Teach-back

Every project README has a **Teach-back** section. Each of us explains the part the *other* person
built, in our own words and without notes. If the explanation has holes, we go through the code
together and write it again. A project isn't finished until both teach-backs are in.

## What every project has

- a **baseline vs challenger** comparison, with one notebook for each model
- one shared **evaluation notebook**
- the models on the **Hugging Face Hub**, each with a **model card**
- a **demo** in `app/`, public on Hugging Face Spaces: a static page if the model fits in a browser, otherwise a Gradio
  app ([where each demo runs](docs/deploy-options.md))
- a **README** with the data, the licences, the results and what we learned
- a **teach-back** from each of us

Decisions that would be hard to undo get a short record in [`docs/adr`](docs/adr).

### Extra for the capstone: work like forward-deployed engineers

These apply **only to [09 Kisan Mitra](09-kisan-mitra/README.md)**, which we treat as work for a real
customer. Projects 02 to 08 don't have them, so there we can spend the time on the models. 01 Akshar was
built before we decided this and keeps what it has.

1. **Discovery:** write the customer brief. Who is it for, what hurts today, and what limits us (Hindi,
   low-end Android, weak internet)?
2. **Criteria:** agree on success criteria we can measure, and merge them *before* building.
3. **Deploy:** ship the winner as an API too (`api/`, FastAPI and Docker), from a pinned model version
   that we can roll back.
4. **Guard:** keep a golden set in `tests/golden/`, and run it against every version we ship.
5. **Measure:** check quality, speed and size against the criteria, and test it with real users.
6. **Report:** write the deployment report, including what we missed, and the customer conversation: the
   two-minute explanation for a client who isn't technical.

## Branches, commits and pull requests

Nobody pushes to `main`. Start every branch from an up-to-date `main`, and work on one at a time:

```powershell
git switch main
git pull --ff-only
git switch -c raj/akshar-mlp-baseline
```

- **Branch names** are `<owner>/<project>-<short-desc>`, for example `bhavesh/akshar-cnn-challenger`.
- **Commits** follow [Conventional Commits](https://www.conventionalcommits.org): `feat`, `fix`, `docs`,
  `test`, `ci`, `chore` or `refactor`, for example `feat(akshar): add MLP baseline`.
- **Pull requests** stay small, link their issue, and need a review from the partner plus a green `ci-ok`
  check.
- **Merging** is by rebase only. Branches are deleted after the merge.

Run the same checks as CI before you push, from the repository root:

```powershell
pip install ruff==0.17.7   # once; the same version as CI
ruff check .
ruff format --check .
pytest              # shared code
pytest 01-akshar    # one project at a time
```

Mark any test that downloads a large model or dataset, or needs a GPU, with `@pytest.mark.heavy`. CI
skips those, so run them yourself.

## Publishing

Weights **never** go in git. `.gitignore` blocks `*.pt`, `*.pth`, `*.safetensors`, `*.bin`, `*.ckpt`,
`*.onnx` and `data/raw/`. Please don't force-add them. The notebooks save to `outputs/`; from there we
push to the [ai-journey-india](https://huggingface.co/ai-journey-india) organisation on the Hugging Face
Hub and tag the version. Check with `hf auth whoami` that you are logged in, then, from the project
folder:

```powershell
hf repos create ai-journey-india/MODEL --exist-ok
hf upload ai-journey-india/MODEL outputs/MODEL/model.safetensors model.safetensors
hf upload ai-journey-india/MODEL MODEL_CARD.md README.md
hf repos tag create ai-journey-india/MODEL v0.1.0
```

**Demos:** small models run in the visitor's browser, on a free static Space in the organisation.
[04 Sadak Suraksha](04-sadak-suraksha/README.md#run-it) shows how. Models that are too large for that get a Gradio Space with
a shared GPU on Raj's or Bhavesh's account. [docs/deploy-options.md](docs/deploy-options.md) has the list, the limits and the reasons.

## Data and licences

- Prefer datasets on the Hugging Face Hub that state a clear licence.
- No licence means no permission. Find another dataset, or ask the author.
- A licence tag on a copy can be wrong, so check the original source too.
- Write the dataset, link and licence in the project README before training on it.
- Never commit data whose licence forbids sharing it.
- Check the licence of code and pre-trained weights too, not only data.
  [ADR 0001](docs/adr/0001-detectors-with-permissive-licences.md) shows how we decide.
- Share-alike and non-commercial terms can also apply to the trained model. Note them in the model card.
- Photos, recordings and messages from real people need their consent, and they never go in git.

## Privacy and secrets

- Log through `common.get_logger`. It masks emails and phone numbers, and it catches some names but not
  all, so don't log raw user input.
- Tokens and keys go in environment variables or a `.env` file, which git ignores. If one ever reaches a
  commit, revoke it first and clean up second.

## Working on a 4 GB GPU

Install the CUDA build of PyTorch once, before any project's requirements:

```powershell
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu132
```

- Train in fp16 with `torch.autocast` and a `GradScaler`. The notebook templates already do this.
- Keep batches small, and use gradient accumulation when you need a larger effective batch.
- If memory runs out, halve the batch first, then lower the image size.
- Close other programs that use the GPU. Windows keeps part of the 4 GB for itself.
- Anything that needs more than 4 GB, or more than about an hour, goes to Colab or Kaggle.

Measured on our laptop (RTX 3050 Ti, 4 GB) with fp16 training at 224 px:

| Model | Largest batch that fits | Start with |
|---|---|---|
| MobileNetV3-Small | 344 | 128 |
| MobileNetV3-Large | 128 | 64 |
| EfficientNet-B0 | 64 | 32 |

Batches near the limit were no faster than small ones, so there is no reason to push it.

## Summary report

Every task ends with a summary report, posted on its pull request or issue:

```markdown
## SUMMARY REPORT
**Task:** what we set out to do
**Done:** what changed, with links to the pull request, model and demo
**Numbers:** the results table (for the capstone: against the success criteria)
**Checks:** what we ran, and what we did not
**Problems:** what broke or is still open
**Next:** the next step, and who takes it
```
