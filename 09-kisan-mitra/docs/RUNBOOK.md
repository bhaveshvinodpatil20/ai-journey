# Runbook: Kisan Mitra

**Version of 2026-12-26.** Short on purpose, for use under stress. All commands run in `09-kisan-mitra`, with the virtual
environment active.

## At a glance

| | |
|---|---|
| What it does | Answers farmers' questions in Hindi on Telegram, by voice |
| Parts | bot (laptop) → gateway (laptop, port 8000) → models on the Space [rajpatil1390/kisan-mitra](https://huggingface.co/spaces/rajpatil1390/kisan-mitra) |
| Health | <http://localhost:8000/health>, and `/health?deep=1` to include the Space |
| Version | <http://localhost:8000/version> |
| Logs | `logs/YYYY-MM-DD.jsonl`, 14 days; the consoles with `docker compose logs` |
| Numbers | `python -m api.metrics --html`, then open `outputs/dashboard.html` |
| Secrets | `.env` in this folder. Nowhere else |
| Contacts | Raj: gateway, speech, Space. Bhavesh: bot, answers, privacy |

## The first time

```powershell
python -m api.keys       # makes .env with an API key and a salt; prints neither
notepad .env             # put in HF_TOKEN and TELEGRAM_BOT_TOKEN
```

- `HF_TOKEN`: Hugging Face → Settings → Access Tokens → **fine-grained**, no write permission. Its account pays the GPU time.
- `TELEGRAM_BOT_TOKEN`: send `/newbot` to @BotFather.

## Start and stop

```powershell
docker compose up --build -d      # start Docker Desktop first
docker compose ps                 # both have to say "healthy"
docker compose logs -f
docker compose down
```

Without Docker, in two terminals:

```powershell
python -m api
python -m bot
```

**Only one bot at a time** may use the token. Two make both of them miss messages.

## When the GPU time of the Space runs out

Each voice question takes 5 to 10 seconds, and a free account has 5 minutes a day: about 25 to 40 questions. The bot then
says "आज के जवाब पूरे हो गए हैं", and the log has `"error": "quota"`. Run the models on the laptop instead:

```powershell
docker compose down
python -m api --local             # a second terminal: python -m bot
```

- It needs the 4 GB GPU for itself, `pip install -r requirements-models.txt`, and about a minute to start.
- It takes one question at a time, 14 to 17 seconds for a voice question.
- `--local --private` also reads the sections that we may not publish. Not for a public address. It needs
  `data/private/hindi.csv`, which is not in git: one of us sends it to the other directly, never through the repo.
- The quota comes back 24 hours after its first use. Go back with `Ctrl+C` in both terminals and `docker compose up -d`.

## What normal looks like

| Signal | Normal | Look into it | Act now |
|---|---|---|---|
| Whole answer, p50 | 6 to 8 s, now and then 15 to 50 s | over 12 s | over 20 s |
| `wait` (queue and network) | 2 s. We saw 29 and 44 s twice in 16 questions | often over 6 s | often over 20 s: use `--local` |
| Failed questions | 0 to 2% | over 5% | over 20% |
| Refusals | depends on the index | a jump from one day to the next | an unsafe question answered: stop the bot |

The first question after a break takes 12 to 20 seconds, while the Space gets a GPU.

## When something breaks

| What you see | Likely cause | What to do |
|---|---|---|
| `failed to connect to the docker API` | Docker Desktop isn't running | `docker desktop start`, wait for `docker version` to show a server. If it hangs: `wsl --shutdown`, start again |
| `API_KEYS or USER_SALT is missing` | no `.env` | `python -m api.keys` |
| The bot restarts again and again | no token, or a wrong one | `docker compose logs bot`, then `.env` |
| The bot is silent, but healthy | another copy of it runs | stop the other one |
| The bot is unhealthy | Telegram can't be reached | check the internet; some networks block Telegram |
| `"error": "quota"` | GPU time used up | the section above |
| `"error": "unavailable"` | the Space sleeps, builds or crashed | open the Space page. Asleep: opening it wakes it, 2 to 5 minutes. Crashed: its Logs tab, then Settings → Restart |
| `"error": "timeout"` | a long queue for GPUs | wait, or `--local` |
| Many 401 | wrong key | the bot and the gateway need the same `.env`; restart both |
| Many 429 | somebody asks more than 6 times a minute or 60 a day | `RATE_PER_MINUTE`, `RATE_PER_DAY` in `.env` |
| A wrong or harmful answer | model or source | **stop the bot first**, note the time, then look for the cause |

## Change the keys

**The gateway key**, without a gap:

```powershell
python -m api.keys --add bot          # the new key works next to the old one
docker compose up -d
python -m api.keys --drop-old bot     # then the old one stops
docker compose up -d
```

**`HF_TOKEN`:** make a new one on Hugging Face, put it into `.env`, `docker compose up -d`, ask one question, delete the old one.

**`TELEGRAM_BOT_TOKEN`:** `/revoke` at @BotFather stops the old one at once. Put the new one into `.env`, `docker compose up -d`.

**`USER_SALT`:** leave it alone. With a new salt nobody can `/delete` what was logged before. If it leaked, delete the
`logs` folder as well.

**If a secret leaked** (a commit, a screenshot, a chat): revoke it where it was made **first**, clean up second.

## Update and roll back the Space

```powershell
python app/deploy.py            # builds build/space and checks that only public sections are in it
python app/deploy.py --upload
```

Roll back: `git switch --detach <last good commit>`, the same two commands, then `git switch -`. Afterwards ask one question
about the KCC and one about a pesticide.

Last good version: the merge commit of "09 production".

## If somebody wants their data deleted

They send `/delete` to the bot. It takes all their lines out of `logs/` at once. If the bot is down: start it, Telegram keeps
their message for 24 hours. We can't look a person up by name, because the log has only codes.

What `/delete` doesn't reach: the chat itself (they delete it in Telegram) and the consoles of Docker, which have times and
topics but no code.

## If personal data leaks

1. Stop the part that leaks: `docker compose down`.
2. Write down what leaked, when, and who could see it.
3. Tell each other at once, and decide together how to tell the people affected.
4. Delete the leaked copy, and add a test that would have caught it.

## Afterwards

Open an issue: what happened, how we noticed, how long it lasted, what we change. No blame.
