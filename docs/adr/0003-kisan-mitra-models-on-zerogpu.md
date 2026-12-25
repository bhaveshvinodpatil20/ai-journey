# 0003: Kisan Mitra's models run on Raj's ZeroGPU Space, with the laptop as the spare

- **Status:** accepted
- **Date:** 2026-12-25
- **Project:** 09 Kisan Mitra
- **Decided by:** Raj, Bhavesh

## Context

One voice question needs speech to text, a search, a language model of 4 billion weights and text to speech. What we
measured in 06 and 07:

| | Laptop (RTX 3050 Ti, 4 GB) | ZeroGPU Space |
|---|---|---|
| Answer from the language model, median | 9.7 s in Hindi (4-bit) | 4.7 s in Hindi (bfloat16) |
| Speech to text, seconds for one second of speech | 0.14 | 0.13 |
| Limit | 4 GB, of which the language model takes 3.1 | 5 minutes of GPU time a day on a free account |

Raj's account has two places for ZeroGPU Spaces. The second is free for this project
([deploy options](../deploy-options.md)).

## Decision

**All GPU models go on Raj's ZeroGPU Space.** The bot on the laptop calls it. When the daily GPU time is used up or the
Space doesn't answer, the bot runs **the same engine on the laptop**, more slowly.

Every model runs inside **one** `@spaces.GPU` call for each question. In 06, a model on the CPU next to one on ZeroGPU
made every call fail with "No CUDA GPUs are available".

## Alternatives

| Option | Good | Bad | Why not |
|---|---|---|---|
| Laptop only | No quota, audio stays with us | About twice as slow, everything has to fit in 4 GB | Our spare, not our first choice |
| Space only | Fast | About 25 to 30 voice questions a day, then nothing | A pilot day can need more |
| A paid GPU server | Fast, no quota | Costs money every hour | No budget |
| A model behind a paid API | Best Hindi | Farmers' questions go to one more company, costs per question | Not needed until we know that ours is too weak |

## Consequences

- One engine, two places. `src/` may not assume either: precision and device are settings.
- The GPU models have to fit in 4 GB together, or be loaded in turns. We measure both.
- The quota is Raj's, because the bot calls the Space with Raj's token. At about 10 GPU seconds a question that is 25 to
  30 a day.
- The question and the voice go to a Hugging Face server. The consent text has to say so. The Space stores nothing.
- The success criterion for speed counts on the Space. Until it is deployed, our numbers are from the laptop.

We would look at this again if the free quota changes, or if more than one question in five ends up on the laptop.
