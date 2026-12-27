---
title: Bhasha Bodh
emoji: 💬
colorFrom: yellow
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Works out what a Hindi or Hinglish sentence asks for
models:
  - ai-journey-india/bhasha-bodh-gru
  - ai-journey-india/bhasha-bodh-muril
datasets:
  - AmazonScience/massive
thumbnail: https://huggingface.co/spaces/ai-journey-india/README/resolve/main/assets/bhasha-bodh.png
---

Type a request in Hindi, and the page names the three things you most likely want: an alarm, the weather, a song, or one of 57
others, in English and Hindi. With the larger model you can also write Hinglish: "kal subah 6 baje alarm laga do".

- **A demo.** It only names the request and doesn't carry it out. It knows 60 requests to a voice assistant and always answers
  with one of them, even if you ask for something else.
- **Two models, version `v0.1.0`:**
  [bhasha-bodh-gru](https://huggingface.co/ai-journey-india/bhasha-bodh-gru) is 1 MB and answers at once, but only reads
  Devanagari. [bhasha-bodh-muril](https://huggingface.co/ai-journey-india/bhasha-bodh-muril) also reads Hinglish. It is a
  143 MB download, so use Wi-Fi.
- **Runs on your device.** The page downloads a model once and does all the work in the browser. Your text is never uploaded.
- **Training data:** the Hindi part of [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) by FitzGerald and
  others at Amazon (2022), CC BY 4.0. Our own code is MIT.

Built by [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) as part of
[ai-journey](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/05-bhasha-bodh).
