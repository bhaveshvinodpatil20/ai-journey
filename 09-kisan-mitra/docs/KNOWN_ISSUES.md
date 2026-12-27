# Known issues

Diagnosed on 2026-12-27. Nothing in the code was changed.

## 1. The Telegram bot answered every message with "माफ़ कीजिए, अभी कुछ गड़बड़ है…"

**Status:** open. It paused the pilot.

### Symptom

In the last pilot test, on 2026-12-27 with the real Telegram, the bot sent its general error text to every message: voice,
text, and also the unsafe question, which should get a fixed refusal.

### Cause

**The bot gets no answer when the gateway isn't running, or can't start because port 8000 is taken.** In the pilot test it
got none. No question reached the gateway, so none reached the models. The fault is
between the bot and port 8000 on the laptop, not in the engine, the safety rules or the Space. The Space was not used at
all: the gateway had been started with `--local`.

The unsafe question failed in the same way because the refusal is made in the engine, behind the gateway. The bot has no
rules of its own.

**What we could not find out:** why nothing answered on port 8000 at that moment. The consoles of the bot and the gateway
were not kept. What fits the evidence: the gateway had been stopped or its window was closed, or it could not take the port.

### Evidence

| What we looked at | What it shows |
|---|---|
| `logs/2026-12-27.jsonl` | Two lines only: `start`, backend `local`, at 15:31:17 and 15:35:50 (IST). **No `ask`, `rejected` or `error` line.** The gateway writes one for every question, also for a wrong key, a limit or a crash of a model |
| File times and shell history | `python -m api --local`, then `python -m bot`, first run at 15:36:30, after the second start of the gateway. `.env` was saved at 15:37:32 |
| `.env` | `BOT_API_KEY` is one of the `API_KEYS`. A wrong key would also have left a `rejected` line |
| `bot/gateway.py`, `bot/texts.py` | If the connection fails, the code is `unavailable`, and its text is exactly the one that the testers saw |

Reproduced on the same laptop, with the real bot process and the stand-in for Telegram from `tests/fake_telegram.py`:

| Gateway | Text | Unsafe question | Voice |
|---|---|---|---|
| nothing on the port | "अभी कुछ गड़बड़ है", at once | the same | the same |
| `python -m api --local`, the command of the pilot | right answer, 14.7 s | **refused**, 5.1 s | understood and answered, 19.9 s |

In the first case the bot's console says `no answer: unavailable` for each message, and the gateway's log stays empty, as in
the pilot.

**Three things that hid the fault:**

1. **The `start` line does not mean that the gateway listens.** It is written before the port is opened. With port 8000 taken, a
   second gateway writes `start` and then stops with `[Errno 10048]`. We tried it.
2. **The bot starts without a gateway and doesn't say so.** It logs `unavailable`, but not whether the connection was refused,
   the address was wrong or the Space was down. The farmer gets the same text for all of them.
3. **The runbook explains `unavailable` only with the Space.** It doesn't mention that the gateway may be missing. Loading the local
   models takes one to two minutes, and until then nothing answers on the port.

### Proposed fix

1. **Run the gateway and the bot together with `docker compose`,** with health checks and restart policies, so that neither runs
   without the other. `docker-compose.yml` has these already, but the pilot didn't use it: in Docker the models run on the Space,
   and the pilot started `--local` by hand. So we also have to choose: the pilot uses the Space, or the local engine gets a place in
   the compose file.
2. **The bot checks the gateway's `/health`,** when it starts and in its heartbeat. If there is no answer, it says clearly that the
   **service is offline**, on its console and to the farmer, and not "something went wrong".
3. Log the kind of the connection error in the bot (its type only, never the text of a question).
4. Write the `start` line of the gateway only when the port is open.
5. Refuse unsafe questions in the bot too, with the danger rule that needs no model, so that a missing gateway can't switch
   it off.
6. A row in the runbook: "every message gets the general error, and the log has no `ask` line: the gateway isn't running".
   In the pilot checklist: one text, one voice and one unsafe question through the **real** bot before the first tester.
7. Keep the consoles of both programs in a file during a pilot.

**Done when** the three questions of point 6 get the right answer through the real Telegram, and stopping the gateway
gives a clear line in the bot's console within a minute.

## 2. The "practice 20" questions are not the blind set

The 20 practice questions were **written by an AI**, not by us and not by farmers. They are fine for trying things out, but
**they are not the blind set, and no result on them may be reported as a blind result.** The blind set
([`tests/blind/`](../tests/blind/README.md)) is still empty: Raj and Bhavesh have to write it themselves, by its rules, before
anybody runs it. Until then there is no number for how good the engine is on new questions.
