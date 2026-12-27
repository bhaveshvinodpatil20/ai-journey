# Runbook: SERVICE NAME

For whoever is on call, including someone who didn't build it. Keep it short enough to use under stress.

## At a glance

| | |
|---|---|
| What it does | |
| Who uses it | |
| Where it runs | |
| Health check | `/health` |
| Current version | `/version` |
| Last good version | |
| Logs | |
| Contacts | |

## Start, stop, restart

```powershell
# the exact commands to start, stop and restart the service
```

## What normal looks like

| Signal | Normal | Look into it | Act now |
|---|---|---|---|
| p95 latency | | | |
| Error rate | | | |
| Questions per hour | | | |
| "Not helpful" feedback | | | |

## When something breaks

| What you see | Likely cause | What to do |
|---|---|---|
| `/health` fails | The service is down | Restart it, then check the logs |
| `model_loaded` is `false` | Wrong `MODEL_REPO` or `MODEL_VERSION`, or the Hub is unreachable | Fix the setting, or roll back |
| Slow answers | Cold start, or too much traffic | |
| Many 429 errors | Rate limit reached | Find the key, then decide whether to raise its limit |
| Many 401 errors | Wrong or expired API key | |
| The bot is silent | Webhook or polling stopped, or the token was revoked | |
| Wrong or harmful answers | Model or source problem | Roll back first, investigate second |

## Roll back

1. Set `MODEL_VERSION` to the last good version and restart.
2. Check `/version` and ask one known question.
3. Tell the users if they noticed.

## If personal data leaks

1. Stop the service, or the part that leaks.
2. Write down what leaked, when, and who could see it.
3. Tell each other at once, then decide together how to tell the people affected.
4. Delete the leaked copy and add a test that would have caught it.

## Afterwards

Open an issue with what happened, how we noticed, how long it lasted, and what we will change. No blame.
