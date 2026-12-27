<p align="center"><img src="docs/assets/hero.png" alt="AI Journey: eight live deep-learning demos for India, from handwriting to Hindi speech, and a capstone. By Raj Patil and Bhavesh Patil" width="100%"></p>

# AI Journey

> **Deep learning and Hugging Face projects with an Indian twist, built on Microsoft's [AI-For-Beginners](https://github.com/microsoft/AI-For-Beginners).**

[![CI](https://github.com/bhaveshvinodpatil20/ai-journey/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/bhaveshvinodpatil20/ai-journey/actions/workflows/ci.yml)
[![Live demos: 8](https://img.shields.io/badge/Live_demos-8-2ea44f?logo=huggingface&logoColor=white)](#projects)
[![Models on the Hub: 14](https://img.shields.io/badge/Models_on_the_Hub-14-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/ai-journey-india)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Handbook: PDF, 49 pages](https://img.shields.io/badge/Handbook-PDF,_49_pages-14213D)](docs/AI_Journey_Handbook.pdf)

Eight small products and a capstone, from reading handwritten Devanagari to a voice assistant for farmers. Each of the eight has a
running demo, published models and an honest report. The capstone is a prototype, run like work for a real customer.

**[📗 The handbook (PDF, 49 pages)](docs/AI_Journey_Handbook.pdf)**: the projects, the theory behind them, results and limits, with a source for every number.
**[🤗 Models and demos](https://huggingface.co/ai-journey-india)**: the ai-journey-india organisation on Hugging Face.
**[🌾 Kisan Mitra](https://github.com/kisan-mitra-ai/kisan-mitra)**: where the capstone continues, in its own repository.

## Project gallery

[![The nine projects: Akshar, Fasal Doctor, Kolam Kala, Sadak Suraksha, Bhasha Bodh, Samvidhan Saathi, Awaaz, Dabbawala DQN and Kisan Mitra](docs/assets/gallery.png)](#projects)

<sub>Photos in the screenshots: PlantVillage (CC BY-SA 3.0) and RDD2022 (CC BY-SA 4.0).</sub>

## Projects

| Project | What it does | Demo | Models |
|---|---|---|---|
| **[01 Akshar](01-akshar/README.md)** | Reads one handwritten Devanagari letter or digit. | [Demo](https://huggingface.co/spaces/ai-journey-india/akshar) | [CNN](https://huggingface.co/ai-journey-india/akshar-cnn) · [MLP](https://huggingface.co/ai-journey-india/akshar-mlp-numpy) |
| **[02 Fasal Doctor](02-fasal-doctor/README.md)** | Spots crop disease from a phone photo of a leaf. | [Demo](https://huggingface.co/spaces/ai-journey-india/fasal-doctor) | [EfficientNet-B0](https://huggingface.co/ai-journey-india/fasal-doctor-efficientnet-b0) · [CNN from scratch](https://huggingface.co/ai-journey-india/fasal-doctor-scratch-cnn) |
| **[03 Kolam Kala](03-kolam-kala/README.md)** | Draws new kolam patterns in the style of the traditional dot grids. | [Demo](https://huggingface.co/spaces/ai-journey-india/kolam-kala) | [DCGAN](https://huggingface.co/ai-journey-india/kolam-kala-dcgan) · [VAE](https://huggingface.co/ai-journey-india/kolam-kala-vae) |
| **[04 Sadak Suraksha](04-sadak-suraksha/README.md)** | Finds potholes and cracks in road photos. | [Demo](https://huggingface.co/spaces/ai-journey-india/sadak-suraksha) | [SSDLite](https://huggingface.co/ai-journey-india/sadak-suraksha-ssdlite) · [RT-DETRv2](https://huggingface.co/ai-journey-india/sadak-suraksha-rtdetr) |
| **[05 Bhasha Bodh](05-bhasha-bodh/README.md)** | Works out what a Hindi or Hinglish sentence is asking for. | [Demo](https://huggingface.co/spaces/ai-journey-india/bhasha-bodh) | [MuRIL](https://huggingface.co/ai-journey-india/bhasha-bodh-muril) · [bi-GRU](https://huggingface.co/ai-journey-india/bhasha-bodh-gru) |
| **[06 Samvidhan Saathi](06-samvidhan-saathi/README.md)** | Answers questions about the Constitution of India and cites the Article. | [Demo](https://huggingface.co/spaces/rajpatil1390/samvidhan-saathi) | [Search index](https://huggingface.co/ai-journey-india/samvidhan-saathi-index) |
| **[07 Awaaz](07-awaaz/README.md)** | Turns spoken Hindi into text. | [Demo](https://huggingface.co/spaces/Bhavesh2039/awaaz) | [Whisper small, Hindi](https://huggingface.co/ai-journey-india/awaaz-whisper-small-hi) · [LoRA adapter](https://huggingface.co/ai-journey-india/awaaz-whisper-small-hi-lora) |
| **[08 Dabbawala DQN](08-dabbawala-dqn/README.md)** | Learns a good lunchbox delivery round, inspired by Mumbai's dabbawalas. | [Demo](https://huggingface.co/spaces/ai-journey-india/dabbawala-dqn) | [DQN](https://huggingface.co/ai-journey-india/dabbawala-dqn) |
| **[09 Kisan Mitra](09-kisan-mitra/README.md)** | Ask a farming question aloud in Hindi and hear the answer in Hindi. | [Prototype](https://huggingface.co/spaces/rajpatil1390/kisan-mitra) | no model of its own: uses [02](https://huggingface.co/ai-journey-india/fasal-doctor-efficientnet-b0) and [07](https://huggingface.co/ai-journey-india/awaaz-whisper-small-hi) |

01 to 08 are published. **The capstone, 09, is a frozen prototype (v0.1).** It is built and measured on our own golden set, but
the blind test and the pilot with real users are **not done**: the Telegram bot failed end to end
([known issues](09-kisan-mitra/docs/KNOWN_ISSUES.md)). Its development continues at
[kisan-mitra-ai/kisan-mitra](https://github.com/kisan-mitra-ai/kisan-mitra).

## Results at a glance

![One headline number per project. 01: accuracy from 95.20 to 99.48%. 02: 98.6% in the lab, 28.8% in the field. 03: 607 against 25 valid and different kolams. 04: mAP@0.5 of 0.208 in India. 05: Hinglish accuracy from 0.217 to 0.850. 06: Hindi Recall@5 from 0.00 to 0.73. 07: word error rate from 0.806 to 0.261. 08: 0.6 against 30 ms per decision. 09: 10 of 10 unsafe questions refused](docs/assets/results.png)

<details>
<summary><b>What we learned across the projects</b></summary>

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

</details>

## How we work

```mermaid
flowchart LR
    B["Baseline<br/>built by one of us"] --> E["One shared notebook<br/>same data, metric, machine"]
    C["Challenger<br/>built by the other"] --> E
    E --> S["The numbers decide<br/>which model ships"]
    S --> P["Pull request<br/>review + green CI"]
    P --> H["Hugging Face Hub<br/>versioned model + card"]
    H --> D["Live demo<br/>Hugging Face Space"]
```

Two of us build every project together. One builds a **baseline**, the other a **challenger**, and one
shared notebook decides which model ships. Then we swap roles. The rules are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Skills demonstrated

| Skill | Where to see it |
|---|---|
| Deep learning from scratch | [01](01-akshar/README.md): backpropagation and SGD in NumPy, gradients checked numerically |
| Fine-tuning | [02](02-fasal-doctor/README.md) EfficientNet, [04](04-sadak-suraksha/README.md) RT-DETRv2, [05](05-bhasha-bodh/README.md) MuRIL, [07](07-awaaz/README.md) Whisper with LoRA, on a 4 GB laptop GPU |
| Generative models | [03](03-kolam-kala/README.md): VAE and DCGAN, with a rule check for every sample |
| Retrieval and language models | [06](06-samvidhan-saathi/README.md): hybrid search, reranking, answers with citations and refusals |
| Reinforcement learning | [08](08-dabbawala-dqn/README.md): DQN and Double DQN against a genetic algorithm |
| Honest evaluation | Field tests, leak-free splits, confidence ranges, and targets set before building |
| Deployment | ONNX in the browser, Gradio on ZeroGPU, FastAPI, Docker, versioned models with rollback |
| Responsible engineering | [Decision records](docs/adr/README.md), licence checks, masked logs, a [blameless postmortem](docs/incidents/2026-12-26-restricted-text.md) |

<details>
<summary><b>Concepts and lessons, project by project</b></summary>

| Project | Concepts | AI-For-Beginners lessons |
|---|---|---|
| [01 Akshar](01-akshar/README.md) | backpropagation and SGD written by hand, CNNs, augmentation, overfitting | 03 Perceptron · 04 Own framework · 05 Frameworks · 07 ConvNets |
| [02 Fasal Doctor](02-fasal-doctor/README.md) | CNNs from scratch, fine-tuning, Grad-CAM, class imbalance, the gap between lab and field | 07 ConvNets · 08 Transfer learning |
| [03 Kolam Kala](03-kolam-kala/README.md) | latent spaces, VAEs, adversarial training, judging generated images | 09 Autoencoders and VAEs · 10 GANs |
| [04 Sadak Suraksha](04-sadak-suraksha/README.md) | bounding boxes, anchors, IoU, non-maximum suppression, set prediction, mAP | 06 Intro to computer vision · 11 Object detection |
| [05 Bhasha Bodh](05-bhasha-bodh/README.md) | TF-IDF, word embeddings and how to plot them, recurrent networks, fine-tuning BERT | 13 Text representation · 14 Embeddings · 16 RNNs · 18 Transformers · 19 NER |
| [06 Samvidhan Saathi](06-samvidhan-saathi/README.md) | retrieval, sentence embeddings, grounded generation, citations | 14 Embeddings · 18 Transformers · 20 Language models |
| [07 Awaaz](07-awaaz/README.md) | spectrograms, sequence-to-sequence models, LoRA, word error rate | 16 RNNs · 17 Generative networks · 18 Transformers |
| [08 Dabbawala DQN](08-dabbawala-dqn/README.md) | search heuristics, genetic algorithms, Q-learning, replay buffers, target networks | 21 Genetic algorithms · 22 Deep reinforcement learning |
| [09 Kisan Mitra](09-kisan-mitra/README.md) | combining models, serving, privacy, preparing a pilot | 24 AI ethics, plus the lessons behind projects 02, 05, 06 and 07 |

</details>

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

<details>
<summary><b>What's in a project folder</b></summary>

| Path | What it holds |
|---|---|
| `README.md` | Highlights, how it works, results, limitations, data and licences |
| `notebooks/` | Baseline, challenger and shared evaluation, ready for Colab |
| `src/` | The model code that the notebooks and the app share |
| `app/` | The demo: a static page in 03 to 05 and 08, a Gradio app in the others |
| `tests/` | Fast tests |
| `MODEL_CARD.md` | What the model is, and where it fails |

01 and the capstone, 09, also have a customer brief, success criteria, an API in `api/`, a golden set in
`tests/golden/` and a deployment report. [CONTRIBUTING.md](CONTRIBUTING.md#what-every-project-has) says why.

Shared code for private logging, feedback and timing is in [`src/common`](src/common). Document
templates are in [`docs`](docs).

</details>

## Team

| | GitHub |
|---|---|
| **Raj Patil** | [@rajpatil1390](https://github.com/rajpatil1390) |
| **Bhavesh Patil** | [@bhaveshvinodpatil20](https://github.com/bhaveshvinodpatil20) |

| Project | Baseline and demo | Challenger, evaluation and write-up |
|---|---|---|
| [01 Akshar](01-akshar/README.md) | Raj | Bhavesh |
| [02 Fasal Doctor](02-fasal-doctor/README.md) | Bhavesh | Raj |
| [03 Kolam Kala](03-kolam-kala/README.md) | Raj | Bhavesh |
| [04 Sadak Suraksha](04-sadak-suraksha/README.md) | Bhavesh | Raj |
| [05 Bhasha Bodh](05-bhasha-bodh/README.md) | Raj | Bhavesh |
| [06 Samvidhan Saathi](06-samvidhan-saathi/README.md) | Bhavesh | Raj |
| [07 Awaaz](07-awaaz/README.md) | Raj | Bhavesh |
| [08 Dabbawala DQN](08-dabbawala-dqn/README.md) | Bhavesh | Raj |
| [09 Kisan Mitra](09-kisan-mitra/README.md) | split by component | split by component |

Every change goes through a pull request, with an approval from the other person and green checks. Our first project was
[ml-journey](https://github.com/rajpatil1390/ml-journey): eight classic machine-learning apps.

## License

Code is under the [MIT License](LICENSE). Datasets and base models keep their own licences: see each
project's README and model card.
