# ai-journey

Deep learning and Hugging Face projects with an Indian twist, built on Microsoft's
[AI-For-Beginners](https://github.com/microsoft/AI-For-Beginners).

Nine small products, from reading handwritten Devanagari to a voice assistant for farmers. Each one
ends with a running demo, published models and an honest report. The last one, the capstone, is run like
work for a real customer.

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

## Team

| | GitHub |
|---|---|
| Raj | [@rajpatil1390](https://github.com/rajpatil1390) |
| Bhavesh Patil | [@bhaveshvinodpatil20](https://github.com/bhaveshvinodpatil20) |

How we work together is in [CONTRIBUTING.md](CONTRIBUTING.md). Our models, datasets and demos live in
the [ai-journey-india](https://huggingface.co/ai-journey-india) organisation on Hugging Face.

## License

Code is under the [MIT License](LICENSE). Datasets and base models keep their own licences: see each
project's README and model card.
