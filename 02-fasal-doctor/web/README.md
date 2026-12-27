---
title: Fasal Doctor
emoji: 🌿
colorFrom: yellow
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Names the likely disease on a leaf. Not expert advice.
models:
  - ai-journey-india/fasal-doctor-efficientnet-b0
thumbnail: https://huggingface.co/spaces/ai-journey-india/README/resolve/main/assets/fasal-doctor.png
---

Photograph one leaf of corn, bell pepper, potato or tomato and see the three most likely answers, in
English and Hindi, with a heatmap of where the model looked.

- **Not expert advice: confirm with your local Krishi Vigyan Kendra.** In our test with photos from real
  fields, only about 3 in 10 answers were right, even though 99 in 100 were right on lab photos. It often
  calls a healthy plant sick.
- **Runs on your device.** The page downloads the model once and does all the work in the browser. Your
  photo is never uploaded.
- **Model:** [fasal-doctor-efficientnet-b0](https://huggingface.co/ai-journey-india/fasal-doctor-efficientnet-b0),
  version `v0.1.0`. It knows 19 conditions of four crops and nothing else.
- **Example photos:** PlantVillage by Mohanty, Hughes and Salathé (2016), CC BY-SA 3.0. Our own code is MIT.

Built by [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) as part of
[ai-journey](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/02-fasal-doctor).
