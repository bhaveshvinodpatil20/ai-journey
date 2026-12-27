---
title: Kisan Mitra
emoji: 🌾
colorFrom: yellow
colorTo: green
sdk: gradio
sdk_version: 6.33.1
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Farm schemes in Hindi, by voice, from official pages
models:
  - ai-journey-india/awaaz-whisper-small-hi
  - ai-journey-india/fasal-doctor-efficientnet-b0
  - Qwen/Qwen3.5-4B
  - hexgrad/Kokoro-82M
  - intfloat/multilingual-e5-small
  - cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
thumbnail: https://huggingface.co/spaces/ai-journey-india/README/resolve/main/assets/kisan-mitra.png
---

> **Prototype v0.1.** No farmer has tested it yet, and it has only been measured on questions that we wrote ourselves.
> Development continues at [github.com/kisan-mitra-ai/kisan-mitra](https://github.com/kisan-mitra-ai/kisan-mitra).

Ask a question about a government scheme for farmers aloud in Hindi, and hear the answer in Hindi. The answer names the
section of the official page that it comes from.

Built by [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) as part of
[ai-journey](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/09-kisan-mitra). Our models are in the
[ai-journey-india](https://huggingface.co/ai-journey-india) organisation.

**It can be wrong, and the office decides.** Free help for farmers in India: Kisan Call Centre, 1800-180-1551.

- **What it knows:** 15 sections on the Kisan Credit Card, two on the Soil Health Card, and one each on PM-KISAN and crop
  insurance. The other official pages may only be published with permission, so their text is not here. For
  those questions it says that it has no answer, and links the official website.
- **Sources:** Reserve Bank of India, *Commercial Banks - Kisan Credit Card (KCC) Scheme Directions, 2026*
  ([rbi.org.in](https://www.rbi.org.in/)), and releases of the Press Information Bureau ([pib.gov.in](https://pib.gov.in/)).
  Their text is unchanged; the Hindi next to it is ours. Neither of them has anything to do with this project.
- **What it refuses:** names and doses of pesticides, always. And it names no disease from a photo, because our leaf model
  is wrong too often in the field.
- **Models:** [Awaaz](https://huggingface.co/ai-journey-india/awaaz-whisper-small-hi) hears,
  [Fasal Doctor](https://huggingface.co/ai-journey-india/fasal-doctor-efficientnet-b0) (CC BY-SA 3.0) looks at leaves,
  [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache-2.0) writes, and
  [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0) speaks.
- **GPU time:** each question costs some seconds of your free daily GPU time on Hugging Face.
- **Your voice, photo or question is sent to this Space to be answered. We don't keep it.** An uploaded file is deleted
  within about ten minutes.

**API:** `Client("rajpatil1390/kisan-mitra").predict("text", "केसीसी का ब्याज कितना है?", True, api_name="/ask")`. For
`"voice"` and `"photo"` the second value is the file as base64.

Our own code is MIT.
