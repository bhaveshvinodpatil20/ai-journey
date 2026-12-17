---
title: Fasal Doctor
colorFrom: yellow
colorTo: green
sdk: gradio
sdk_version: 6.33.1
python_version: "3.12"
app_file: app/app.py
pinned: false
license: mit
models:
  - ai-journey-india/fasal-doctor-efficientnet-b0
---

Photograph one leaf of corn, bell pepper, potato or tomato and see the three most likely answers, in
English and Hindi, with a heatmap of where the model looked.

**Not expert advice: confirm with your local Krishi Vigyan Kendra.** In our test with photos from real
fields, only about 3 in 10 answers were right.

This Gradio app runs on your own computer. The public demo is the static page in `web/`, because a
Gradio Space needs a paid plan. The settings above are for the day we have one.

Built by Raj and Bhavesh Patil as part of
[ai-journey](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/02-fasal-doctor).

- Model: [fasal-doctor-efficientnet-b0](https://huggingface.co/ai-journey-india/fasal-doctor-efficientnet-b0)
- Example photos: PlantVillage (Mohanty et al., 2016), CC BY-SA 3.0
- Privacy: we keep only the guess and your yes or no. Photos are deleted within about 10 minutes.
