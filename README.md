# ai-journey

Deep learning and Hugging Face projects with an Indian twist, built on Microsoft's
[AI-For-Beginners](https://github.com/microsoft/AI-For-Beginners).

Eight small products and a capstone, from reading handwritten Devanagari to a voice assistant for farmers. Each of the eight has a
running demo, published models and an honest report. The capstone is a prototype, run like work for a real customer.

Two of us build every project together. One builds a **baseline**, the other a **challenger**, and one
shared notebook decides which model ships. Then we swap roles.

## Projects

| Project | What it does | AI-For-Beginners lessons | Concepts | Baseline | Challenger | Demo | Model |
|---|---|---|---|---|---|---|---|
| [01 Akshar](01-akshar/README.md) | Reads one handwritten Devanagari letter or digit. | 03 Perceptron · 04 Own framework · 05 Frameworks · 07 ConvNets | backpropagation and SGD written by hand, CNNs, augmentation, overfitting | Raj | Bhavesh | [Demo](https://huggingface.co/spaces/ai-journey-india/akshar) | [CNN](https://huggingface.co/ai-journey-india/akshar-cnn) · [MLP](https://huggingface.co/ai-journey-india/akshar-mlp-numpy) |
| [02 Fasal Doctor](02-fasal-doctor/README.md) | Spots crop disease from a phone photo of a leaf. | 07 ConvNets · 08 Transfer learning | CNNs from scratch, fine-tuning, Grad-CAM, class imbalance, the gap between lab and field | Bhavesh | Raj | [Demo](https://huggingface.co/spaces/ai-journey-india/fasal-doctor) | [EfficientNet-B0](https://huggingface.co/ai-journey-india/fasal-doctor-efficientnet-b0) · [CNN from scratch](https://huggingface.co/ai-journey-india/fasal-doctor-scratch-cnn) |
| [03 Kolam Kala](03-kolam-kala/README.md) | Draws new kolam patterns in the style of the traditional dot grids. | 09 Autoencoders and VAEs · 10 GANs | latent spaces, VAEs, adversarial training, judging generated images | Raj | Bhavesh | [Demo](https://huggingface.co/spaces/ai-journey-india/kolam-kala) | [DCGAN](https://huggingface.co/ai-journey-india/kolam-kala-dcgan) · [VAE](https://huggingface.co/ai-journey-india/kolam-kala-vae) |
| [04 Sadak Suraksha](04-sadak-suraksha/README.md) | Finds potholes and cracks in road photos. | 06 Intro to computer vision · 11 Object detection | bounding boxes, anchors, IoU, non-maximum suppression, set prediction, mAP | Bhavesh | Raj | [Demo](https://huggingface.co/spaces/ai-journey-india/sadak-suraksha) | [SSDLite](https://huggingface.co/ai-journey-india/sadak-suraksha-ssdlite) · [RT-DETRv2](https://huggingface.co/ai-journey-india/sadak-suraksha-rtdetr) |
| [05 Bhasha Bodh](05-bhasha-bodh/README.md) | Works out what a Hindi or Hinglish sentence is asking for. | 13 Text representation · 14 Embeddings · 16 RNNs · 18 Transformers · 19 NER | TF-IDF, word embeddings and how to plot them, recurrent networks, fine-tuning BERT | Raj | Bhavesh | [Demo](https://huggingface.co/spaces/ai-journey-india/bhasha-bodh) | [MuRIL](https://huggingface.co/ai-journey-india/bhasha-bodh-muril) · [bi-GRU](https://huggingface.co/ai-journey-india/bhasha-bodh-gru) |
| [06 Samvidhan Saathi](06-samvidhan-saathi/README.md) | Answers questions about the Constitution of India and cites the Article. | 14 Embeddings · 18 Transformers · 20 Language models | retrieval, sentence embeddings, grounded generation, citations | Bhavesh | Raj | [Demo](https://huggingface.co/spaces/rajpatil1390/samvidhan-saathi) | [Search index](https://huggingface.co/ai-journey-india/samvidhan-saathi-index) |
| [07 Awaaz](07-awaaz/README.md) | Turns spoken Hindi into text. | 16 RNNs · 17 Generative networks · 18 Transformers | spectrograms, sequence-to-sequence models, LoRA, word error rate | Raj | Bhavesh | [Demo](https://huggingface.co/spaces/Bhavesh2039/awaaz) | [Whisper small, Hindi](https://huggingface.co/ai-journey-india/awaaz-whisper-small-hi) · [LoRA adapter](https://huggingface.co/ai-journey-india/awaaz-whisper-small-hi-lora) |
| [08 Dabbawala DQN](08-dabbawala-dqn/README.md) | Learns a good lunchbox delivery round, inspired by Mumbai's dabbawalas. | 21 Genetic algorithms · 22 Deep reinforcement learning | search heuristics, genetic algorithms, Q-learning, replay buffers, target networks | Bhavesh | Raj | [Demo](https://huggingface.co/spaces/ai-journey-india/dabbawala-dqn) | [DQN](https://huggingface.co/ai-journey-india/dabbawala-dqn) |
| [09 Kisan Mitra](09-kisan-mitra/README.md) | Ask a farming question aloud in Hindi and hear the answer in Hindi. | 24 AI ethics, plus the lessons behind projects 02, 05, 06 and 07 | combining models, serving, privacy, preparing a pilot | Shared | Shared | [Prototype](https://huggingface.co/spaces/rajpatil1390/kisan-mitra) | no model of its own: uses [02](https://huggingface.co/ai-journey-india/fasal-doctor-efficientnet-b0) and [07](https://huggingface.co/ai-journey-india/awaaz-whisper-small-hi) |

01 to 08 are published. **The capstone, 09, is a frozen prototype (v0.1).** It is built and measured on our own golden set, but
the blind test and the pilot with real users are **not done**: the Telegram bot failed end to end
([known issues](09-kisan-mitra/docs/KNOWN_ISSUES.md)). Its development continues at
[kisan-mitra-ai/kisan-mitra](https://github.com/kisan-mitra-ai/kisan-mitra).

## What we learned

- **A good test score is not the real world.** Fasal Doctor is right on 98.6% of lab photos and 28.8% of field photos (02). The
  road-damage model falls from 0.43 to 0.18 on India (04). Models trained only on our data read Devanagari, but not Hindi in Latin letters (05).
- **Check the data before the model.** A handy copy of the road dataset had no real potholes in it (04), and a quarter of the Articles in a
  copy of the Constitution differed from the official text (06).
- **Look at the output, not only at the score.** Grad-CAM showed a model reading the background (02). A GAN drew only valid kolams, all
  of them the same (03). A speech model with a terrible score had heard every word and written it in Latin letters (07).
- **Start with something simple.** Counting words beat our word vectors (05), keyword search matched embeddings in English (06), and "go
  to the nearest stop" stays within 1.7 minutes of the trained network (08).
- **A little of the right data goes far.** 6.7 hours of Hindi and 27 minutes of training on a laptop took the word error rate from 0.81 to
  0.26 (07).
- **Working parts are not a working product.** The capstone passed its tests with a stand-in for Telegram, and failed with the real one
  because the bot didn't reach the gateway (09). Test the whole chain, the way a user will meet it.
- **Licences decide what can ship.** 46 of the 65 scheme sections need permission, so the public capstone answers far less than the one on our
  laptop (09).

Each project's README has its own list, with the numbers behind it.

## What's in a project folder

| Path | What it holds |
|---|---|
| `README.md` | Data and licences, results, what we learned, teach-back |
| `notebooks/` | Baseline, challenger and shared evaluation, ready for Colab |
| `src/` | The model code that the notebooks and the app share |
| `app/` | The demo: a static page in 03 to 05 and 08, a Gradio app in the others |
| `tests/` | Fast tests |
| `MODEL_CARD.md` | What the model is, and where it fails |

01 and the capstone, 09, also have a customer brief, success criteria, an API in `api/`, a golden set in
`tests/golden/` and a deployment report. [CONTRIBUTING.md](CONTRIBUTING.md#what-every-project-has) says why.

Shared code for private logging, feedback and timing is in [`src/common`](src/common). Document
templates are in [`docs`](docs), and our study notes are in [`00-notes`](00-notes).

## Get started

```powershell
git clone https://github.com/bhaveshvinodpatil20/ai-journey.git
cd ai-journey
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
cd 01-akshar
pip install -e .. -r requirements.txt
pytest
```

With an NVIDIA GPU, install the CUDA build of PyTorch first:
[CONTRIBUTING.md](CONTRIBUTING.md#working-on-a-4-gb-gpu) shows how.

## Team and how we work together

| | GitHub |
|---|---|
| Raj | [@rajpatil1390](https://github.com/rajpatil1390) |
| Bhavesh Patil | [@bhaveshvinodpatil20](https://github.com/bhaveshvinodpatil20) |

- **Baseline against challenger.** In 01 to 08 each of us built one model, and one shared notebook compared them on the same data.
  The roles changed with every project. The capstone was split by component.
- **Review.** Every change goes through a pull request, with an approval from the other person and green checks.
- **Teach-back.** Each of us explains the part that the other one built, in our own words.

**Teach-backs still open:** the texts in these projects are drafts until both of us have rewritten our part without notes.

| Project | Raj | Bhavesh |
|---|---|---|
| [01 Akshar](01-akshar/README.md#teach-back) | draft | draft |
| [02 Fasal Doctor](02-fasal-doctor/README.md#teach-back) | draft | draft |
| [03 Kolam Kala](03-kolam-kala/README.md#teach-back) | draft | draft |
| [04 Sadak Suraksha](04-sadak-suraksha/README.md#teach-back) | draft | draft |
| [05 Bhasha Bodh](05-bhasha-bodh/README.md#teach-back) | draft | draft |
| [06 Samvidhan Saathi](06-samvidhan-saathi/README.md#teach-back) | draft | draft |
| [07 Awaaz](07-awaaz/README.md#teach-back) | draft | draft |
| [08 Dabbawala DQN](08-dabbawala-dqn/README.md#teach-back) | draft | draft |
| [09 Kisan Mitra](09-kisan-mitra/README.md#teach-back) | not written | not written |

The rules are in [CONTRIBUTING.md](CONTRIBUTING.md). Our models, datasets and demos live in
the [ai-journey-india](https://huggingface.co/ai-journey-india) organisation on Hugging Face.

## License

Code is under the [MIT License](LICENSE). Datasets and base models keep their own licences: see each
project's README and model card.
