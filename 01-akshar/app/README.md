---
title: Akshar
emoji: ✍️
colorFrom: yellow
colorTo: green
sdk: gradio
sdk_version: 6.33.1
python_version: "3.12"
app_file: app/app.py
pinned: false
license: mit
short_description: Reads one handwritten Devanagari letter or digit
models:
  - ai-journey-india/akshar-cnn
thumbnail: https://huggingface.co/spaces/ai-journey-india/README/resolve/main/assets/akshar.png
---

Draw or photograph one handwritten Devanagari consonant or digit and see the three most likely readings.

This Gradio app runs on your own computer. The public demo is the static page in `web/`, because a
Gradio Space needs a paid plan. The settings above are for the day we have one.

Built by [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) as part of
[ai-journey](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/01-akshar).

- Model: [akshar-cnn](https://huggingface.co/ai-journey-india/akshar-cnn), 99.5% accurate on 13,800 test
  images. It knows 36 consonants and 10 digits, but no vowels, matras or words.
- Training data: UCI Devanagari Handwritten Character Dataset by Shailesh Acharya and Prashnna Gyawali
  (2015), CC BY 4.0. The example pictures come from it too.
- Privacy: we keep only the guess and your answer. Pictures are deleted within about 10 minutes.
