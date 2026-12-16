# 09 · Kisan Mitra: a voice assistant for farmers (capstone)

Ask a farming question aloud in Hindi and hear the answer in Hindi.

**Status:** not started · **Demo:** TODO · **Model:** TODO

**Built by:** Raj and Bhavesh, split by component (see below)

## Customer brief

Write this first, before any modelling. The first two rows are a draft to argue with.

| | |
|---|---|
| **User persona** | A farmer with a low-end Android phone, weak internet and Telegram installed (draft) |
| **Problem** | Good advice exists, but it is written in English and spread over many websites (draft) |
| **What they do today** | TODO |
| **Constraints** | Hindi first; a low-end Android phone with 2-3 GB of RAM; weak or patchy internet; TODO |
| **Not in scope** | TODO |

## Success criteria

Agree on these numbers **before** building and commit them before the first training run. If a target
changes later, say why in the pull request.

| Criterion | How we measure it | Target |
|---|---|---|
| Quality | share of pilot questions answered correctly, judged by both of us | TODO |
| Golden set | mean score in `tests/golden` | TODO (the template starts at 0.80) |
| Speed | p95 latency of `/predict` on a CPU | TODO ms |
| Size | model file on disk | TODO MB |
| Usefulness | people who finish the task without help | TODO of 5 |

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

| Dataset | Link | Licence | Rows used | Splits |
|---|---|---|---|---|
| TODO | TODO | TODO | TODO | TODO |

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
