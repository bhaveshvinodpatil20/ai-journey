---
title: Samvidhan Saathi
emoji: 📜
colorFrom: yellow
colorTo: green
sdk: gradio
sdk_version: 6.33.1
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Questions on India's Constitution, cited by Article
models:
  - ai-journey-india/samvidhan-saathi-index
  - Qwen/Qwen3.5-4B
  - intfloat/multilingual-e5-small
  - cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
thumbnail: https://huggingface.co/spaces/ai-journey-india/README/resolve/main/assets/samvidhan-saathi.png
---

Ask a question about the Constitution of India, in English or Hindi. The answer cites the Article, as [Art. 21], and the
Article's text is quoted below it.

Built by [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) as part of
[ai-journey](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/06-samvidhan-saathi). Our models and data are in the
[ai-journey-india](https://huggingface.co/ai-journey-india) organisation.

**Educational tool, not legal advice.** It can be wrong, and it only knows the text of the Constitution, not court
judgments or other laws.

- **Two ways to answer.** *Quote only* finds the best-matching Article with keyword search (BM25) and quotes it word for
  word. It runs on the CPU, uses no GPU time, and reads English words only. *Explain* finds four Articles by meaning and by
  keywords, sorts them with a small reranker, and lets a small language model answer from them, in the language of the
  question, citing each sentence. If they don't answer the question, it says so.
- **The text** is the official English text of the Legislative Department, *as on 10 September 2026*, up to the
  Constitution (One Hundred and Sixth Amendment) Act, 2023. Later amendments are missing. We checked it Article by Article
  against the copy we started from: [how](https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/06-samvidhan-saathi#data-and-licence).
- **Models:** the search index [ai-journey-india/samvidhan-saathi-index](https://huggingface.co/ai-journey-india/samvidhan-saathi-index),
  version `v0.1.0`, with its model card;
  [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) (MIT) and
  [mmarco-mMiniLMv2](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) (Apache-2.0) for the search; and
  [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache-2.0) for the answers, on a shared ZeroGPU.
- **GPU time.** Each *Explain* answer uses about 5 seconds of your daily free GPU time on Hugging Face (we measured 3 to 6).
  When it runs out, the page quotes the best Article instead. Logging in gives you more.
- **Your question is sent to this Space to be answered. We don't keep it.**

Our own code is MIT.
