---
title: AI Journey India
emoji: 🇮🇳
colorFrom: yellow
colorTo: green
sdk: static
pinned: false
license: mit
thumbnail: https://huggingface.co/spaces/ai-journey-india/README/resolve/main/assets/hero.png
---

![AI Journey: eight live deep-learning demos for India, and a capstone. By Raj Patil and Bhavesh Patil](https://huggingface.co/spaces/ai-journey-india/README/resolve/main/assets/hero.png)

# AI Journey India 🇮🇳

**Deep learning projects for Indian users: Hindi, low-end phones and real-world constraints.** Built by [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20), following
Microsoft's open [AI-For-Beginners](https://github.com/microsoft/AI-For-Beginners) curriculum.

| Project | What it does | Demo | Models |
|---|---|---|---|
| **[01 Akshar](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/01-akshar)** | Reads one handwritten Devanagari letter or digit. | [Demo](https://huggingface.co/spaces/ai-journey-india/akshar) | [CNN](https://huggingface.co/ai-journey-india/akshar-cnn) · [MLP](https://huggingface.co/ai-journey-india/akshar-mlp-numpy) |
| **[02 Fasal Doctor](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/02-fasal-doctor)** | Spots crop disease from a phone photo of a leaf. | [Demo](https://huggingface.co/spaces/ai-journey-india/fasal-doctor) | [EfficientNet-B0](https://huggingface.co/ai-journey-india/fasal-doctor-efficientnet-b0) · [CNN from scratch](https://huggingface.co/ai-journey-india/fasal-doctor-scratch-cnn) |
| **[03 Kolam Kala](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/03-kolam-kala)** | Draws new kolam patterns in the style of the traditional dot grids. | [Demo](https://huggingface.co/spaces/ai-journey-india/kolam-kala) | [DCGAN](https://huggingface.co/ai-journey-india/kolam-kala-dcgan) · [VAE](https://huggingface.co/ai-journey-india/kolam-kala-vae) |
| **[04 Sadak Suraksha](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/04-sadak-suraksha)** | Finds potholes and cracks in road photos. | [Demo](https://huggingface.co/spaces/ai-journey-india/sadak-suraksha) | [SSDLite](https://huggingface.co/ai-journey-india/sadak-suraksha-ssdlite) · [RT-DETRv2](https://huggingface.co/ai-journey-india/sadak-suraksha-rtdetr) |
| **[05 Bhasha Bodh](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/05-bhasha-bodh)** | Works out what a Hindi or Hinglish sentence is asking for. | [Demo](https://huggingface.co/spaces/ai-journey-india/bhasha-bodh) | [MuRIL](https://huggingface.co/ai-journey-india/bhasha-bodh-muril) · [bi-GRU](https://huggingface.co/ai-journey-india/bhasha-bodh-gru) |
| **[06 Samvidhan Saathi](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/06-samvidhan-saathi)** | Answers questions about the Constitution of India and cites the Article. | [Demo](https://huggingface.co/spaces/rajpatil1390/samvidhan-saathi) | [Search index](https://huggingface.co/ai-journey-india/samvidhan-saathi-index) |
| **[07 Awaaz](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/07-awaaz)** | Turns spoken Hindi into text. | [Demo](https://huggingface.co/spaces/Bhavesh2039/awaaz) | [Whisper small, Hindi](https://huggingface.co/ai-journey-india/awaaz-whisper-small-hi) · [LoRA adapter](https://huggingface.co/ai-journey-india/awaaz-whisper-small-hi-lora) |
| **[08 Dabbawala DQN](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/08-dabbawala-dqn)** | Learns a good lunchbox delivery round, inspired by Mumbai's dabbawalas. | [Demo](https://huggingface.co/spaces/ai-journey-india/dabbawala-dqn) | [DQN](https://huggingface.co/ai-journey-india/dabbawala-dqn) |
| **[09 Kisan Mitra](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/09-kisan-mitra)** | Ask a farming question aloud in Hindi and hear the answer in Hindi. | [Prototype](https://huggingface.co/spaces/rajpatil1390/kisan-mitra) | no model of its own: uses [02](https://huggingface.co/ai-journey-india/fasal-doctor-efficientnet-b0) and [07](https://huggingface.co/ai-journey-india/awaaz-whisper-small-hi) |

01 to 08 are published. **Kisan Mitra (09) is a frozen prototype, v0.1:** the blind test and the pilot with real users are not done.

![One headline number per project: accuracy, error rates and where each model falls short](https://huggingface.co/spaces/ai-journey-india/README/resolve/main/assets/results.png)

## How we work

Every project has a **baseline** and a **challenger**, built by one of us each and compared in one notebook. Each one ends with an
honest evaluation, a model card that says where the model fails, and a live demo.

## Links

- 💻 **Code, results and limitations:** [ai-journey on GitHub](https://github.com/bhaveshvinodpatil20/ai-journey)
- 📗 **Handbook (PDF):** [the projects, the theory and the numbers](https://github.com/bhaveshvinodpatil20/ai-journey/blob/main/docs/AI_Journey_Handbook.pdf)
- 🌾 **Where the capstone continues:** [kisan-mitra-ai/kisan-mitra](https://github.com/kisan-mitra-ai/kisan-mitra)
- 📊 **Our first project:** [ml-journey](https://github.com/rajpatil1390/ml-journey), eight classic machine-learning apps
