# Where to run demos that need a server

01 and 02 run in the visitor's browser, on a free static Space. **06 Samvidhan Saathi** (embeddings and a small
language model) and **07 Awaaz** (Whisper small) are too heavy for that on a phone. This note compares the free
options. Tested and checked on 2026-12-17; free plans change, so check again before you build on one.

## Recommendation

**A Gradio Space on ZeroGPU, under a personal Hugging Face account.** It is free, it runs our Gradio apps almost
unchanged, and it is the only free option here with a GPU. The models and their cards stay in the
[ai-journey-india](https://huggingface.co/ai-journey-india) organisation, and the org card links to the demo.

| Project | Demo | Fallback if ZeroGPU is full or goes away |
|---|---|---|
| 06 Samvidhan Saathi | ZeroGPU Space, Raj's account | A static page with the BM25 baseline: it finds and quotes the Article, without a language model |
| 07 Awaaz | ZeroGPU Space, Raj's account | A static page with Whisper tiny |

That uses both of Raj's free places. If 09 Kisan Mitra needs one too, it has to come from Bhavesh's account, which
we have not checked.

## What we tested

With a small private Gradio app on the account `rajpatil1390` (free plan):

| Test | Result |
|---|---|
| Gradio Space on free **CPU basic**, personal account | **Refused:** `402 Payment Required`, needs PRO ($9 a month) |
| The same in the organisation | **Refused:** needs a Team plan ($20 a month for each person) |
| Gradio Space on **ZeroGPU**, personal account | **Works.** Running about a minute after the upload. A tiny GPU call took about 5 seconds, most of it waiting |

We have not tested a real model there yet, or how long a visitor waits when it is busy.

## The options

| | ZeroGPU Space, personal account | Streamlit Community Cloud | Static page |
|---|---|---|---|
| Cost | free | free | free |
| Hardware | a shared GPU with 48 GB, for up to 60 seconds a call by default | up to 2 CPU cores and 2.7 GB of memory | the visitor's own phone |
| 06 with e5-small and a 0.5B language model | fits | tight: the language model alone is 1 GB on disk | about 600 MB to download, too much for a phone |
| 07 with Whisper small | fits | fits, but slow on a CPU | about 250 MB to download, too much on a weak connection |
| 07 with Whisper tiny | fits | fits | about 40 MB, possible |
| Our Gradio app | works, plus `@spaces.GPU` on the function that runs the model | has to be rewritten in Streamlit | has to be rewritten in JavaScript |
| Who can deploy | each of us, at most 2 Spaces on a free account | **only Bhavesh:** it needs admin rights on this repo, and Raj has write access | each of us, in the organisation |
| Goes to sleep | after about 48 hours without visitors | after 12 hours without visitors | never |
| Privacy | the question or recording goes to a server | the same | nothing leaves the phone |

Download sizes are for the 8-bit versions on the Hub.

## Before we use ZeroGPU

- **Visitors have a daily limit:** 2 minutes of GPU time without logging in, 5 minutes with a free account. Keep
  calls short, set `@spaces.GPU(duration=...)` as low as possible, and tell people when the limit is the problem.
- **Don't pin our torch version.** The Space brings its own (2.13.0 in our test), and 2.14.1 from our GPU setup was
  not on its list of supported versions.
- **Load the model at the top of the file,** not inside the GPU function. Hugging Face says this is much
  faster.
- **Rules for a free account:** verified email, older than 30 days, at most 2 ZeroGPU Spaces, Gradio only.
- **Say where the data goes.** In 01 and 02 we promise that nothing leaves the phone. That is not true here, above
  all for voice recordings in 07. Don't store them, and say so on the page.
- **The demo belongs to one person.** If that account goes, so does the demo, so keep everything it needs in this
  repo.

Sources: [Spaces overview](https://huggingface.co/docs/hub/spaces-overview),
[ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu), [Hugging Face prices](https://huggingface.co/pricing),
Streamlit Community Cloud [limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app) (its
numbers are from February 2024) and
[permissions](https://docs.streamlit.io/deploy/streamlit-community-cloud/status).
