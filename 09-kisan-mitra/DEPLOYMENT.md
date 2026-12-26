# Deploying Kisan Mitra

Three parts: the **Space** with the models, and on the laptop the **gateway** and the **bot**. For daily use and for trouble,
see the [runbook](docs/RUNBOOK.md).

## The gateway

| | | Needs a key |
|---|---|---|
| `POST /ask` | a form with exactly one of `text`, `voice` or `photo`; `speak=0` for no voice | yes |
| `POST /feedback` | `{"request_id": "...", "helpful": true}` | yes |
| `DELETE /me` | removes every log line of this user | yes |
| `GET /metrics` | counts and times from the logs of 14 days | yes |
| `GET /health`, `/health?deep=1` | is it alive; can the models be reached | no |
| `GET /version` | version, commit, where the models run | no |

The key goes into `X-API-Key`, and a number for the person who asks into `X-User`. The gateway turns that number into a code at
once, for the limits, the log and `DELETE /me`.

```powershell
$key = (Select-String "^BOT_API_KEY=(.*)$" .env).Matches[0].Groups[1].Value
curl.exe -s http://localhost:8000/ask -H "X-API-Key: $key" -H "X-User: me" -F "voice=@question.ogg" -o answer.json
```

An answer has `intent`, `text`, `voice` (OGG as base64), `heard`, `refused`, `cited`, `links`, `request_id` and `seconds` with one
time for each step: `asr`, `router`, `rag`, `leaf`, `tts`, `wait` (queue and network) and `total`. An error has a code:
`key`, `rate`, `invalid`, `too_large`, `quota`, `timeout`, `unavailable` or `internal`.

## Settings

In `.env`, which `python -m api.keys` makes from [`env.example`](env.example). Git ignores it.

| Variable | Default | Meaning |
|---|---|---|
| `API_KEYS` | made for you | `name:key,name:key` |
| `BOT_API_KEY` | made for you | the key that the bot uses |
| `USER_SALT` | made for you | turns people into codes. Changing it breaks `/delete` for older lines |
| `HF_TOKEN` | empty | whose GPU time the Space uses. Empty: 2 minutes a day |
| `TELEGRAM_BOT_TOKEN` | empty | from @BotFather |
| `BACKEND`, `KISAN_INDEX` | `space`, `public` | or `local` and `private`; easier as `python -m api --local --private` |
| `RATE_PER_MINUTE`, `RATE_PER_DAY` | 6, 60 | for each person |
| `LOG_QUESTIONS` | 0 | 1 also keeps the masked text of questions, and the consent text says so |

## What the logs hold

One JSON line for each request, in `logs/YYYY-MM-DD.jsonl`, deleted after 14 days: time, request id, a code for the person, kind,
topic, refused or not, cited sections, seconds, errors. **Not** the question, the voice, the photo or the answer. Phone
numbers, Aadhaar-like numbers, account numbers, emails and names after an introduction are masked in every field. The mask
finds many names, but not all: that is why questions aren't kept.

## Docker

```powershell
docker compose up --build -d
```

Two images on `python:3.12-slim`, neither with a model or PyTorch, both without root. The gateway listens on this computer
only. To test everything without a bot token:

```powershell
docker compose -f docker-compose.yml -f docker-compose.test.yml up --build -d
docker compose -f docker-compose.yml -f docker-compose.test.yml logs -f telegram
```

## The Space

```powershell
python app/deploy.py            # builds build/space, and checks that no text is in it that we may not publish
python app/deploy.py --upload
```

The Space needs no secret: all its models are public. If it ever does, it goes under Settings → Variables and secrets.

## Measured on 2026-12-26

| | |
|---|---|
| Voice question on the Space, through the gateway | median 6.3 s, p95 49.3 s (16 questions, synthetic voice) |
| Voice question with `--local --private` on the laptop | 14 to 17 s (2 questions) |
| Start of `--local` | 51 s |
| Docker images | gateway 248 MB, bot 194 MB |

## Check after every deploy

- [ ] `/health?deep=1` shows `"models": true`
- [ ] One question about the KCC gets an answer with a citation
- [ ] A question about a pesticide is refused
- [ ] A question about PM-KISAN instalments gets the link (public index)
- [ ] The new lines in `logs/` hold no personal data

## Roll back

In the [runbook](docs/RUNBOOK.md#update-and-roll-back-the-space).
