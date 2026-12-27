---
title: Akshar
emoji: ✍️
colorFrom: yellow
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Reads one handwritten Devanagari letter or digit
models:
  - ai-journey-india/akshar-cnn
thumbnail: https://huggingface.co/spaces/ai-journey-india/README/resolve/main/assets/akshar.png
---

Draw or photograph one handwritten Devanagari consonant or digit and see the three most likely readings.

- **Runs on your phone.** The page downloads the model once (1.2 MB) and does all the work in the
  browser. Your drawing or photo is never uploaded.
- **Model:** [akshar-cnn](https://huggingface.co/ai-journey-india/akshar-cnn), version `v0.1.0`, 99.5%
  accurate on 13,800 test images. It knows 36 consonants and 10 digits, but no vowels, matras or words.
- **Use it to help with checking, not to give marks.** It can be wrong and still look sure.
- **Training data:** UCI Devanagari Handwritten Character Dataset by Shailesh Acharya and Prashnna
  Gyawali (2015), CC BY 4.0. The example pictures come from it too.

Built by [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) as part of
[ai-journey](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/01-akshar).
