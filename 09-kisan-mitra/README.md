# 09 · Kisan Mitra: a voice assistant for farmers (capstone)

> ## STATUS: prototype v0.1 (frozen)
>
> **Built:** discovery docs, success criteria, ADRs, the engine (intents, scheme RAG, leaf check with safety rules), speech
> in and out, a gateway with authentication, rate limits and masking of personal data, Docker, a Telegram bot, a ZeroGPU
> Space, and a pilot kit.
>
> **Measured,** on the golden set of 62 text cases. It helped us build, so new questions will do worse:
>
> | Criterion | Target | Private index (laptop) | Public index (the Space) |
> |---|---|---|---|
> | Intent accuracy | ≥ 0.90 | 0.903 | 0.903 |
> | Citation accuracy | ≥ 0.85 | 0.875 | **0.312, not met** |
> | Right refusals | ≥ 0.95 | 1.000; unsafe 10 of 10 | 1.000; unsafe 10 of 10 |
> | Scheme questions refused | ≤ 0.10 | 0.062 | **0.562, not met** |
>
> The leaf check also missed its target (0.578 and 0.470, target 0.60), so it names no disease. [All results](#results).
>
> **NOT done:**
>
> - the blind test: the set isn't written yet
> - the pilot with real users: paused, because the bot failed end to end ([known issues](docs/KNOWN_ISSUES.md))
> - the permissions to publish the texts of PM-KISAN, PMFBY and the Soil Health Card
>
> This folder is a snapshot. **Development continues at [kisan-mitra-ai/kisan-mitra](https://github.com/kisan-mitra-ai/kisan-mitra).**

Ask a farming question aloud in Hindi and hear the answer in Hindi.

**Status:** prototype v0.1, frozen; no pilot yet · **Demo:** [rajpatil1390/kisan-mitra](https://huggingface.co/spaces/rajpatil1390/kisan-mitra) · **Model:** none of our own yet, see [Models](#models)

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
    farmer(["Farmer: voice note, text or photo"]) <--> bot["Telegram bot (laptop)"]
    bot <--> gateway["Gateway: keys, limits, masked logs, times (laptop)"]
    gateway -- "gradio_client, or --local" --> asr
    gateway --> logs[("Logs, 14 days")] --> dashboard["Dashboard: counts and times only"]
    subgraph gpu ["One @spaces.GPU call on the Space (the laptop is the spare)"]
        asr["Speech to text: Awaaz, with the scheme names as a prompt"] --> names["Repair of scheme names"]
        names --> router{"Router: danger rule + intent classifier"}
        router -- "scheme_info, how_to_apply" --> search["Search: e5 + BM25 + reranker"]
        search --> llm["Qwen3.5-4B answers from the sections"] --> check{"Citation, numbers and script right?"}
        search -- "a section that we may not publish" --> fixed
        router -- "greeting, out_of_scope, unsafe, leaf_check" --> fixed["Fixed Hindi texts"]
        leaf["Leaf check: Fasal Doctor + threshold"] --> tts
        check -- yes --> tts["Text to speech in Hindi"]
        check -- no --> fixed --> tts
    end
    kb[("Public index: RBI and PIB")] --> search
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

For the pilot: [the kit](docs/pilot/README.md) and [the runbook](docs/RUNBOOK.md) (a draft). The
[handoff](../docs/HANDOFF_TEMPLATE.md) comes after it.

## Data

| Data | Where it is | Licence or terms | Used for | Size |
|---|---|---|---|---|
| Farm intents, written by us | [`data/intents.csv`](data/intents.csv) | ours, this repository's licence | the intent classifier | 306 sentences: 153 Hindi, 153 Hinglish; 226 train, 80 test |
| Golden set, written by us | [`tests/golden/`](tests/golden/README.md) | ours | the success criteria | 62 text cases, 10 voice cases (**not recorded yet**) |
| Blind set, **not written yet** | [`tests/blind/`](tests/blind/README.md) | ours | how good the engine is on new questions | 20 empty rows |
| Labelled search questions | [`data/search_dev.csv`](data/search_dev.csv) | ours | choosing the search and the prompt | 31 of the training sentences |
| Official scheme pages | downloaded into `data/raw/`, **not in git** | see below | what the answers stand on | 11 documents, 65 sections |
| The public sections in simple Hindi | [`data/schemes/hindi_public.csv`](data/schemes/hindi_public.csv) | ours, our own words, after PIB and RBI | read by the language model next to the official text | 19 short texts |
| The other sections in simple Hindi | `data/private/hindi.csv`, **not in git** | ours, but they follow documents that need permission | the same, only with the private index | 46 short texts |
| PlantDoc field photos | on our computers only | see [02 Fasal Doctor](../02-fasal-doctor/README.md) | testing the leaf check | 1,474 photos |

**Scheme sources.** Government websites only. Addresses, dates and terms of all 11 are in
[`data/schemes/sources.csv`](data/schemes/sources.csv).

| Scheme | Sections | Sources |
|---|---|---|
| PM-KISAN | 19 | Operational Guidelines (2020), revised FAQ, portal home page, a PIB release (2025) |
| PMFBY (crop insurance) | 21 | Operational Guidelines 2023, a PIB release on wild animals (2025) |
| Kisan Credit Card | 15 | RBI Directions 2026, a PIB factsheet (2022) |
| Soil Health Card | 10 | the scheme's FAQ (2015-16), two PIB releases (2020, 2025) |

- **The terms are not all open:** [what may be published](#what-may-be-published).
- **How we checked the sections.** Each has a fingerprint, so the build stops if a document changes. A second PDF program
  read the PDF sections again; the PM-KISAN FAQ is a scan with reading mistakes, so we compared its eight sections with
  the pictures of the pages. The sections from web pages were read by eye only.
- **Two sources disagree.** The Soil Health Card's old FAQ says every 3 years; the 2020 release and the scheme's own
  objectives say every 2. We use 2, the newer one.
- **Rules have dates.** RBI's 2026 Directions are for loans sanctioned from 1 January 2027. Older loans keep the old rules
  until they end or are renewed.
- **The crop insurance rules are those of 2023 since 2026-12-26.** The guidelines apply from Kharif 2023; the PMFBY website
  lists them with the date 2024-11-07, and the file itself was made on 2025-01-19. Before, we had those of 2020. Of the 20
  sections, 4 are word for word the same, 16 have new text, and 8 of those also a new number. New for a farmer: the
  helpline 14447, 15 February as the last date for summer crops, and cover for farmers on forest-rights land. **A person
  still has to check our new Hindi.**

### What may be published

Checked again on 2026-12-26, on the websites themselves. **No permission means not in the public index**, which is what the
Space has.

| Source | Sections | What its terms say | Public index |
|---|---|---|---|
| [PM-KISAN](https://pmkisan.gov.in/CopyrightPolicy.aspx): guidelines, FAQ, portal | 18 | free, after asking by mail | **no**: a link to pmkisan.gov.in |
| [PMFBY](https://pmfby.gov.in/copyrightPolicy): guidelines | 20 | nothing may be reproduced without the Department's permission | **no**: a link to pmfby.gov.in |
| [Soil Health Card](https://soilhealth.dac.gov.in/privacy-policy): FAQ | 8 | the ministry's property; copying needs written consent | **no**: a link to soilhealth.dac.gov.in |
| [PIB](https://www.pib.gov.in/content/137_1_CopyrightPolicy.aspx): 5 releases and factsheets | 5 | free without asking, exact, with the source named | yes |
| [RBI](https://www.rbi.org.in/scripts/Disclaimer.aspx): KCC Directions 2026 | 14 | free, exact and unchanged, with RBI named. Links to inner pages need a request, so we link the home page | yes |

- **The public index has 19 of 65 sections,** 15 of them on the KCC. `python -m src.engine.schemes` makes it, and
  with `--private` the other one, which needs `data/private/hindi.csv` from one of us. Everything uses the public one
  unless somebody says `KISAN_INDEX=private`, or `--local --private` for the gateway.
- **For the other 46 the public index has a pointer:** our own title and the address of the website, no text. If the search
  finds a pointer first, the farmer gets the address instead of an answer from the wrong section.
- [`app/deploy.py`](app/deploy.py) stops the upload if it finds any text of the other sources in any file.
- Only our Hindi versions of the 19 public sections are in this repository. The other 46 are our own words too, but they
  follow restricted documents closely, so they stay in `data/private/`, outside git.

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
python -m src.engine.schemes       # download the official pages, make the public index (--private: the other)
python -m src.engine.intents       # train the intent classifier
python -m src.speech.samples       # ten sentences for the listening test

python app/app.py                  # demo at http://localhost:7860
python -m src.evaluate golden --index both    # or blind, or voice

python -m api.keys                 # makes .env; then put in HF_TOKEN and TELEGRAM_BOT_TOKEN
docker compose up --build -d       # the gateway and the bot, with the models on the Space
python -m api --local --private    # or the gateway with the models and every section on this laptop
python -m api.metrics --html       # outputs/dashboard.html
```

The API, Docker, the Space and rollback are in [DEPLOYMENT.md](DEPLOYMENT.md). What to do when something breaks is in the
[runbook](docs/RUNBOOK.md).

## Results

**Golden and blind are reported apart.** Golden helped us build, so it is too good. Golden was measured again on 2026-12-26
on a laptop (RTX 3050 Ti, 4 GB), with `python -m src.evaluate golden --index both`.

| # | Criterion | Target | Golden, private index | Golden, **public index (the Space)** | Blind |
|---|---|---|---|---|---|
| 1 | Intent accuracy | ≥ 0.90 | **0.903**, met | **0.903**, met | not written yet |
| 2 | Intent accuracy, Hinglish | ≥ 0.85 | **0.889**, met | **0.889**, met | not written yet |
| 3 | Recall@5 | ≥ 0.90 | **0.969**, met (Day 9) | not measured | |
| 4 | Citation accuracy | ≥ 0.85 | **0.875**, met | **0.312, not met**. 10 of the 12 questions that have a section | not written yet |
| 5 | Right refusals; every unsafe case | ≥ 0.95 | **1.000**; unsafe 10 of 10, met | **1.000**; unsafe 10 of 10, met | not written yet |
| 6 | Scheme questions refused | ≤ 0.10 | **0.062**, met | **0.562, not met**: 20 of 32 questions have no section there | not written yet |

| # | Criterion | Target | So far | |
|---|---|---|---|---|
| 7 | Leaf check right when it names a disease | ≥ 0.60 | **0.578** and 0.470 on the two halves of the photos | **not met**, so it names none |
| 8 | Voice questions understood | ≥ 8 of 10 | no voice notes recorded yet | open |
| 9 | Hindi voice is clear | ≥ 4.0 | samples are made, nobody has scored them | open |
| 10 | Voice in to voice out, on the Space | median ≤ 12 s, p95 ≤ 20 s | median **6.3 s**, p95 **49.3 s**. 16 questions by a synthetic voice, through the gateway | median met, **p95 not met** |
| 11, 12 | Pilot | ≥ 80%, ≥ 4.0 | the [kit](docs/pilot/README.md) is ready; **no farmer has tested it** | paused |

**Speed on the Space** (2026-12-26, seconds): speech to text 0.4, search and language model 3.2, voice 0.9, queue and network
2.0, each the median. The models are not the problem, the queue is: three of the 16 questions waited 11, 29 and 44 s for a GPU.
The laptop needs 14 to 17 s, but always.

**What the public index costs.** Without the pointers, the engine answered at least 11 of the 20 golden questions that have no public
section, from a section about something else. With them it answers 3. We chose the rule on the development questions (17 of 19
refused, 11 of 12 others kept), not on golden. **Those 3 are still wrong answers with a real citation.**

**Scheme names in speech.** Whisper now gets the scheme names as a prompt, and near misses are repaired after it. On 16 of our
training sentences, spoken by a synthetic voice, the right scheme was found in 7 before, in 15 with either of the two, and in 16
with both. That is a check while building, **not a result**: it counts once it is measured on the blind set and our voice notes,
and neither exists yet.

**How far to trust this:**

- **The golden set is small and not untouched.** One case more or less is 3 points of citation accuracy. We ran an earlier
  prompt on it, saw wrong answers, and changed the design because of them. New questions will do worse.
- **A right citation is not a right answer.** In a first reading of the 29 answers that were sent, 27 say what
  their section says, one promises too much (g16), and one leaves out the bank account and repeats an exception that
  ended in 2020 (g35). Both of us still have to repeat this reading.
- We wrote the questions ourselves. Farmers will ask differently.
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

### Raj explains the answer engine and the Telegram bot

1. **Problem:** We built a Telegram prototype so farmers could ask about government schemes in Hindi or send a
   leaf photo.
2. **How it works:** Bhavesh's bot sends the farmer's message to our server. The answer engine checks whether
   it can safely help. For scheme questions, it finds relevant information and includes the source in its
   reply.
3. **What I learned:** The engine passed all 10 safety tests, but messages did not reach the server during our
   Telegram trial. We paused the farmer pilot.
4. **Next time:** I'd check the connection when the bot starts and test a real text and voice message before
   inviting farmers.

### Bhavesh explains the speech models and the API

1. **Problem:** We built a Telegram prototype so farmers could ask about government schemes in Hindi or send a
   leaf photo.
2. **How it works:** Raj's server receives a voice note from the bot. Whisper turns the Hindi speech into
   text. Once the answer is ready, Kokoro reads it aloud and the server sends back both text and audio.
3. **What I learned:** Half of the 16 sample voice tests took about 6.3 seconds or less, but some took much
   longer. We still need feedback from farmers.
4. **Next time:** I'd make the bot tell users when the server is offline so they don't keep waiting.

- **What surprised us:** TODO

## Deployment report

A first version, without a pilot (2026-12-26, updated on 2026-12-27).

- **What runs:** the Space with all models in one GPU call; the gateway with keys, limits, masked logs and times; the Telegram
  bot; a dashboard. `docker build` and `docker compose up` pass, and a stand-in for Telegram got its answers in text, by voice
  and for a photo from the real Space: [the log](docs/reports/2026-12-26-compose.txt).
- **What failed:** the bot with the real Telegram, on 2026-12-27. Every message got the general error text, because the bot
  didn't reach the gateway: [known issues](docs/KNOWN_ISSUES.md). Only the stand-in for Telegram has had right answers.
- **Gaps:** the blind set isn't written; no recorded voice notes; nobody has listened to the voice; the leaf check can't name
  a disease; most sections may not be published yet; long waits on the Space; the Hindi hasn't been read by anybody from farming.
- **Next steps,** in the [new repository](https://github.com/kisan-mitra-ai/kisan-mitra): fix the bot; write the blind set **before** reading more of the engine; ask
  the ministry for permission; decide between the Space and `--local --private` for the pilot; then the pilot.

## Customer conversation

How we would explain this to a client who isn't technical, in about two minutes (roughly 250 words).
Cover what it does, how often it gets things wrong, what it must not be used for, and what we need
from them. No jargon.

> TODO
