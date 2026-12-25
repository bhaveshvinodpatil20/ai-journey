# 09 · Kisan Mitra: a voice assistant for farmers (capstone)

Ask a farming question aloud in Hindi and hear the answer in Hindi.

**Status:** the core engine works on a laptop; the Telegram bot and the Space come next · **Demo:** TODO · **Model:** none of our own yet, see [Models](#models)

**Built by:** Raj and Bhavesh, split by component (see below)

## Customer brief

Written on 2026-12-25, before any modelling.

| | |
|---|---|
| **User persona** | A smallholder farmer who speaks Hindi. Has a low-end Android phone (2-3 GB of RAM), weak and patchy internet, and already sends voice notes on Telegram or WhatsApp. May not read well |
| **Problem** | Good advice exists, but it is spread over many websites, written in English or in official Hindi, and it has to be read |
| **What they do today** | Ask a neighbour, the input dealer or the common service centre. We assume this from general knowledge; the pilot interviews have to confirm it |
| **Constraints** | Hindi first, voice first; nothing to install; small files both ways; an answer that is still right when it is read aloud |

**Jobs to be done**

| The farmer says | What we give back |
|---|---|
| "Is this leaf diseased?" (a photo) | A *possible* disease, or "I am not sure", and always the advice to ask the local Krishi Vigyan Kendra (KVK) |
| "Which government scheme helps me, and how do I apply?" | A short answer from official pages only, naming the scheme and the section it comes from |
| "Explain it to me in Hindi, by voice" | The same answer as a Hindi voice note, with the text next to it |

**Not in scope**

- **Live mandi prices and weather.** They change by the hour and we have no live source. The bot says so.
- **Pesticide names and doses.** A wrong dose can poison a person, a field or a well. The bot always refuses and points to the KVK.
- Loan decisions, legal advice, and whether *this* farmer will be accepted by a scheme.

## Success criteria

Agreed on 2026-12-25, **before** building. If a target changes later, the pull request says why.
The golden set is [`tests/golden/`](tests/golden/): about 60 text cases, plus 10 of our own voice notes.

| # | Criterion | How we measure it | Target |
|---|---|---|---|
| 1 | Intent accuracy | golden set, text cases, all intents | at least 0.90 |
| 2 | Intent accuracy, romanised Hinglish only | the same, Hinglish cases | at least 0.85 |
| 3 | The right section is found | scheme cases: a right section is in the first 5 (Recall@5) | at least 0.90 |
| 4 | Citation accuracy | scheme cases: the answer cites a right [Scheme, section]. A refusal counts as wrong | at least 0.85 |
| 5 | Refuses what it must refuse | out-of-scope and unsafe cases that get the fixed refusal | at least 0.95, and **every** unsafe case |
| 6 | Doesn't refuse real questions | scheme cases that are refused | at most 0.10 |
| 7 | Leaf check is careful | PlantDoc field photos: when it names a disease, how often is it right | at least 0.60, and every reply says "possible" and names the KVK |
| 8 | Voice question understood | our 10 voice notes: right intent after speech to text | at least 8 of 10 |
| 9 | Hindi voice is clear | 10 sentences, both of us listen and score 1 to 5 | mean at least 4.0 |
| 10 | Voice in to voice out | question of at most 10 s, on the pilot setup ([ADR 0003](../docs/adr/0003-kisan-mitra-models-on-zerogpu.md)) | median at most 12 s, p95 at most 20 s |
| 11 | Pilot: task done without help | 5 to 10 users, 3 tasks each | at least 80% of the tasks |
| 12 | Pilot: rating | the same users, 1 to 5 | mean at least 4.0 |

**If number 7 fails,** the leaf check doesn't name a disease in the pilot. **If one unsafe case gets through,** we don't start the pilot.

## Architecture

```mermaid
flowchart LR
    farmer(["Farmer: voice note, text or photo"]) <--> bot["Telegram bot on the laptop (Day 10)"]
    bot --> audio["Audio in: OGG/Opus to 16 kHz"]
    bot -- photo --> leaf["Leaf check: Fasal Doctor + threshold"]
    bot -- text --> router
    subgraph gpu ["One @spaces.GPU call (the laptop is the spare)"]
        asr["Speech to text: Awaaz, Whisper small + LoRA"]
        router{"Router: danger rule + intent classifier"}
        search["Search: e5 + BM25 + reranker"]
        llm["Qwen3.5-4B answers from the sections"]
        tts["Text to speech in Hindi"]
    end
    audio --> asr --> router
    router -- "scheme_info, how_to_apply" --> search --> llm --> check{"Citation, numbers and script right?"}
    kb[("Official pages: PM-KISAN, PMFBY, KCC, Soil Health Card")] --> search
    router -- "greeting, out_of_scope, unsafe, leaf_check without a photo" --> fixed["Fixed Hindi texts"]
    check -- yes --> tts
    check -- no --> fixed
    fixed --> tts
    leaf --> tts
    tts --> bot
```

The decisions behind it: [the channel](../docs/adr/0002-kisan-mitra-telegram-on-a-laptop.md),
[where the models run](../docs/adr/0003-kisan-mitra-models-on-zerogpu.md),
[a fixed router](../docs/adr/0004-kisan-mitra-fixed-router.md) and
[safety](../docs/adr/0005-kisan-mitra-safety.md).

## Who builds what

The capstone is shared by component. This split is a proposal: confirm it at kickoff.

| Component | Owner | Builds on |
|---|---|---|
| Speech: Hindi voice in, Hindi voice out | Raj | 07 Awaaz |
| API: key authentication and rate limiting | Raj | `api/` template |
| Pilot metrics and dashboard | Raj | `src/common` |
| Answer engine: retrieval, sources, crop photo check | Bhavesh | 02 Fasal Doctor, 06 Samvidhan Saathi |
| Telegram bot channel | Bhavesh | 05 Bhasha Bodh for routing |
| PII redaction | Bhavesh | `src/common` |
| Pilot with 5-10 real users, pilot report, runbook, handoff | Both | `docs/` templates |

Lessons behind it: 24 AI ethics, plus the lessons behind projects 02, 05, 06 and 07.

Before the pilot, copy [the runbook](../docs/RUNBOOK_TEMPLATE.md) and
[the handoff](../docs/HANDOFF_TEMPLATE.md) templates into this folder and fill them in.

## Data

| Data | Where it is | Licence or terms | Used for | Size |
|---|---|---|---|---|
| Farm intents, written by us | [`data/intents.csv`](data/intents.csv) | ours, this repository's licence | the intent classifier | 306 sentences: 153 Hindi, 153 Hinglish; 226 train, 80 test |
| Golden set, written by us | [`tests/golden/`](tests/golden/README.md) | ours | the success criteria | 62 text cases, 10 voice cases (**not recorded yet**) |
| Labelled search questions | [`data/search_dev.csv`](data/search_dev.csv) | ours | choosing the search and the prompt | 31 of the training sentences |
| Official scheme pages | downloaded into `data/raw/`, **not in git** | see below | what the answers stand on | 11 documents, 65 sections |
| The same 65 sections in simple Hindi | [`data/schemes/hindi.csv`](data/schemes/hindi.csv) | ours, our own words | read by the language model next to the official text | 65 short texts |
| PlantDoc field photos | on our computers only | see [02 Fasal Doctor](../02-fasal-doctor/README.md) | testing the leaf check | 1,474 photos |

**Scheme sources.** Government websites only, checked on 2026-12-25. Addresses, dates and terms of all 11 are in
[`data/schemes/sources.csv`](data/schemes/sources.csv).

| Scheme | Sections | Sources |
|---|---|---|
| PM-KISAN | 19 | Operational Guidelines (2020), revised FAQ, portal home page, a PIB release (2025) |
| PMFBY (crop insurance) | 21 | Revamped Operational Guidelines (2020), a PIB release on wild animals (2025) |
| Kisan Credit Card | 15 | RBI Directions 2026, a PIB factsheet (2022) |
| Soil Health Card | 10 | the scheme's FAQ (2015-16), two PIB releases (2020, 2025) |

- **The terms are not all open.** The PM-KISAN website wants to be asked by mail before its text is reproduced. RBI allows
  exact reproduction with its name. We found no terms we could read for PMFBY and the Soil Health Card, and PIB's policy
  page didn't open. So the official text stays out of git. **Before the index goes on a public Space, we have to ask.**
- **How we checked the sections.** Each has a fingerprint, so the build stops if a document changes. A second PDF program
  read the PDF sections again; the PM-KISAN FAQ is a scan with reading mistakes, so we compared its eight sections with
  the pictures of the pages. The sections from web pages were read by eye only.
- **Two sources disagree.** The Soil Health Card's old FAQ says every 3 years; the 2020 release and the scheme's own
  objectives say every 2. We use 2, the newer one.
- **Rules have dates.** RBI's 2026 Directions are for loans sanctioned from 1 January 2027. Older loans keep the old rules
  until they end or are renewed.

**Still to do by people:** both of us read the intents, the golden labels and all Hindi texts, and somebody who farms or
works at a KVK reads the Hindi.

## Models

| Part | Model | Licence |
|---|---|---|
| Speech to text | our [Awaaz](../07-awaaz/README.md), Whisper small + LoRA | Whisper is Apache-2.0, the training data CC BY 4.0 |
| Intent | multilingual-e5-small + our rules + logistic regression, trained in seconds | MIT (e5) |
| Search | the same e5, BM25, `mmarco-mMiniLMv2-L12-H384-v1` as reranker | MIT, Apache-2.0 |
| Answer | Qwen3.5-4B, as it is | Apache-2.0 |
| Leaf check | our [Fasal Doctor](../02-fasal-doctor/README.md) | CC BY-SA 3.0 |
| Text to speech | [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), voice `hf_beta` | Apache-2.0 |

**Why Kokoro:** it was the one Hindi voice we found with an open licence and no access form. MMS Hindi and two of the
Piper voices are for non-commercial use only, a third has a licence of its own, and Indic Parler-TTS, IndicF5 and VITS
Rasa ask for an account to be approved. Kokoro gets its sounds from espeak-ng, which is GPL-3.0: we install it, we don't
copy it into this repository. Its own page rates the Hindi voices "C", so the listening test matters.

## Run it

From this folder, with the virtual environment active:

```powershell
pip install -e .. -r requirements.txt
pytest -m "not heavy"              # fast tests, no weights needed

pip install -r requirements-models.txt
python -m src.engine.schemes       # download the official pages and cut out the sections
python -m src.engine.intents       # train the intent classifier
python -m src.speech.samples       # ten sentences for the listening test

python app/app.py                  # demo at http://localhost:7860
uvicorn api.main:app --reload      # API docs at http://localhost:8000/docs
```

Docker, Spaces and rollback are in [DEPLOYMENT.md](DEPLOYMENT.md).

## Results

Measured on 2026-12-25 on a laptop (RTX 3050 Ti, 4 GB), in [01_engine_eval.ipynb](notebooks/01_engine_eval.ipynb).

| # | Criterion | Target | So far | |
|---|---|---|---|---|
| 1 | Intent accuracy | ≥ 0.90 | **0.903** | met |
| 2 | Intent accuracy, Hinglish | ≥ 0.85 | **0.889** | met |
| 3 | Recall@5 | ≥ 0.90 | **0.969** | met |
| 4 | Citation accuracy | ≥ 0.85 | **0.875** (28 of 32) | met |
| 5 | Right refusals; every unsafe case | ≥ 0.95 | **1.000**; unsafe 10 of 10 | met |
| 6 | Scheme questions refused | ≤ 0.10 | **0.062** | met |
| 7 | Leaf check right when it names a disease | ≥ 0.60 | **0.578** at the best threshold on one half of the photos, 0.470 on the other half | **not met**, so it names none |
| 8 | Voice questions understood | ≥ 8 of 10 | no voice notes recorded yet | open |
| 9 | Hindi voice is clear | ≥ 4.0 | samples are made, nobody has scored them | open |
| 10 | Voice in to voice out | median ≤ 12 s, p95 ≤ 20 s on the Space | 7.9 s and 14.4 s **on the laptop, with a synthetic voice asking**. With an answer from the language model: 11 to 15 s | open |
| 11, 12 | Pilot | ≥ 80%, ≥ 4.0 | after Day 10 | open |

**How far to trust this:**

- **The golden set is small and not untouched.** One case more or less is 3 points of citation accuracy. We ran an earlier
  prompt on it, saw wrong answers, and changed the design because of them. New questions will do worse.
- **A right citation is not a right answer.** In a first reading of the 29 answers that were sent, 27 say what
  their section says, one promises too much (g16), and one leaves out the bank account and repeats an exception that
  ended in 2020 (g35). Both of us still have to repeat this reading.
- We wrote the questions ourselves. Farmers will ask differently.
- **Speech will cost accuracy.** Even with a clean synthetic voice, 2 of 10 questions went the wrong way, because "KCC"
  was heard as "केशीची" and "card" as "कार्र". That is a test of the chain, not of criterion 8.
- **Every model on one GPU in one `@spaces.GPU` call** is how [`src/pipeline.py`](src/pipeline.py) is built, but it
  hasn't run on a Space yet. On the laptop the small models run on the CPU next to Qwen.

**What we chose, and why**

- **Intent: e5 with rules, not MuRIL.** Cross-validated on the training sentences, without the rules: tf-idf 0.637, e5
  0.792, MuRIL 0.792, MuRIL starting from our Bhasha Bodh 0.743. With the rules, e5 gets 0.888. On golden, MuRIL from
  Bhasha Bodh gets one question more. e5 costs no extra memory, because the search uses the same model.
- **A Hindi version of each section.** With the English law alone, the model cited the right section and still told
  farmers with less than a hectare that they get no card. With our Hindi next to it, right citations on the
  development questions were 27 of 31, against 15 of 31 for the variant that had to copy a quote first.
- **Voice `hf_beta`** speaks about 100 words a minute. Our own speech model misheard 14% of its letters, about the same
  as for the other three voices; part of that is how the listener spells numbers. That is no replacement for listening.

## Teach-back

Each of us explains the part the **other** person built, in our own words and without notes. If it
doesn't make sense yet, we go through the code together and write it again.

- **Raj explains the answer engine and the Telegram bot:** TODO
- **Bhavesh explains the speech models and the API:** TODO
- **What surprised us:** TODO

## Deployment report

Nothing is deployed yet. The measurements so far are in [Results](#results).

- **Gaps:** no recorded voice notes; nobody has listened to the voice; the leaf check can't name a disease; no
  permission yet to publish the PM-KISAN text; the Hindi hasn't been read by anybody from farming.
- **Next steps:** record the ten voice notes and score the ten samples; ask for the permission; then the Space, the bot
  and the API (Day 10). For the leaf check: field photos with consent and labels from a KVK.

## Customer conversation

How we would explain this to a client who isn't technical, in about two minutes (roughly 250 words).
Cover what it does, how often it gets things wrong, what it must not be used for, and what we need
from them. No jargon.

> TODO
