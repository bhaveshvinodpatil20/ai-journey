# 09 · Kisan Mitra: a voice assistant for farmers (capstone)

Ask a farming question aloud in Hindi and hear the answer in Hindi.

**Status:** core engine in progress · **Demo:** TODO · **Model:** TODO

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
        router{"Router: intent classifier + dose rule"}
        search["Search: e5 + BM25 + reranker"]
        llm["Qwen3.5-4B answers from the sections"]
        tts["Text to speech in Hindi"]
    end
    audio --> asr --> router
    router -- "scheme_info, how_to_apply" --> search --> llm --> check{"Citation valid?"}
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

Reuses the data from earlier projects. Pilot recordings are personal data: ask for consent, mask them, and never commit them.

| Dataset | Licence | Used for | Rows used |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

Raw files go in `data/raw/`, which git ignores.

## Run it

From this folder, with the virtual environment active:

```powershell
pip install -e .. -r requirements.txt
pytest                             # fast tests, no weights needed
python app/app.py                  # demo at http://localhost:7860
uvicorn api.main:app --reload      # API docs at http://localhost:8000/docs
```

Docker, Spaces and rollback are in [DEPLOYMENT.md](DEPLOYMENT.md).

## Results

| | Result |
|---|---|
| Quality (share of pilot questions answered correctly, judged by both of us) | TODO |
| Golden set score | TODO |
| Voice in to voice out, p95 | TODO |
| Pilot users / questions asked | TODO |

## Teach-back

Each of us explains the part the **other** person built, in our own words and without notes. If it
doesn't make sense yet, we go through the code together and write it again.

- **Raj explains the answer engine and the Telegram bot:** TODO
- **Bhavesh explains the speech models and the API:** TODO
- **What surprised us:** TODO

## Deployment report

| Criterion | Target | Result | Met? |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

- **Gaps:** TODO
- **Next steps:** TODO

## Customer conversation

How we would explain this to a client who isn't technical, in about two minutes (roughly 250 words).
Cover what it does, how often it gets things wrong, what it must not be used for, and what we need
from them. No jargon.

> TODO
