---
title: Kolam Kala
emoji: 🪔
colorFrom: red
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Two neural networks draw new kolam patterns
models:
  - ai-journey-india/kolam-kala-vae
  - ai-journey-india/kolam-kala-dcgan
thumbnail: https://huggingface.co/spaces/ai-journey-india/README/resolve/main/assets/kolam-kala.png
---

Press a button and a neural network draws a new kolam: lines that wind around a grid of dots. Choose between
two models, a VAE and a GAN, slide from one kolam to the next, pick your colours and download the picture.

- **The real art is made by people.** Kolam is a floor art of Tamil Nadu, drawn by hand with rice flour, mostly by
  women, fresh every morning. The models have never seen one of theirs: they learned from patterns that a
  small program drew by rule. This page celebrates the art. It doesn't replace the artists.
- **Not every drawing is a correct kolam.** In our test, 61 of 100 drawings by the VAE followed every rule of our program, and
  14 of 100 by the GAN, which also repeats itself.
- **Runs on your device.** The page downloads the models once and draws in the browser. Nothing is uploaded.
- **Models:** [kolam-kala-dcgan](https://huggingface.co/ai-journey-india/kolam-kala-dcgan) and
  [kolam-kala-vae](https://huggingface.co/ai-journey-india/kolam-kala-vae), version `v0.1.0`. Code and weights are MIT.

Built by [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) as part of
[ai-journey](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/03-kolam-kala).
