# Deploying Samvidhan Saathi

## Settings

The API and the demo app read the same environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_REPO` | empty | Hub repo, for example `ai-journey-india/samvidhan-saathi`. Empty means "run without a model" |
| `MODEL_VERSION` | `main` | Hub tag. Always pin a tag such as `v0.1.0` outside development |
| `MODEL_FILE` | `model.safetensors` | File inside the Hub repo |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `FEEDBACK_PATH` | `feedback.jsonl` | Where the demo app stores feedback |

## Publish a model version

Weights live on the Hub, never in git. Check that you are logged in with `hf auth whoami` first.

```powershell
hf upload ai-journey-india/samvidhan-saathi outputs/model.safetensors model.safetensors
hf upload ai-journey-india/samvidhan-saathi MODEL_CARD.md README.md
hf repos tag create ai-journey-india/samvidhan-saathi v0.1.0
```

## Run it locally

From this folder:

```powershell
$env:MODEL_REPO = "ai-journey-india/samvidhan-saathi"
$env:MODEL_VERSION = "v0.1.0"
uvicorn api.main:app --port 8000
```

```powershell
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/predict -Method Post -ContentType "application/json" -Body '{"input": "test"}'
```

## Run it in Docker

From the repository root (CPU only):

```powershell
docker build -f 06-samvidhan-saathi/api/Dockerfile -t samvidhan-saathi-api:v0.1.0 .
docker run --rm -p 8000:8000 -e MODEL_REPO=ai-journey-india/samvidhan-saathi -e MODEL_VERSION=v0.1.0 samvidhan-saathi-api:v0.1.0
```

## Run the demo as a Hugging Face Space

From this folder. The Space needs its own layout, so collect the files first:

```powershell
Remove-Item build/space -Recurse -Force -ErrorAction SilentlyContinue
New-Item build/space -ItemType Directory -Force | Out-Null
Copy-Item app/README.md, app/requirements.txt build/space
Copy-Item app, src build/space -Recurse
Copy-Item ../src/common build/space/common -Recurse
hf upload ai-journey-india/samvidhan-saathi-demo build/space . --repo-type space --exclude "**/__pycache__/**"
```

Set `MODEL_REPO` and `MODEL_VERSION` under the Space's **Settings > Variables**. A free Space loses
its local files on restart, so download `feedback.jsonl` before you restart it.

## Budget

Fill in the targets from "Success criteria" in the README, then measure on a CPU.

| | Budget | Measured |
|---|---|---|
| p95 latency of `/predict` | TODO ms | TODO |
| Cold start (container start to `model_loaded: true`) | TODO s | TODO |
| Model file | TODO MB | TODO |
| Docker image | TODO MB | TODO |
| Memory in use | TODO MB | TODO |

## Check after every deploy

- [ ] `/health` shows `"model_loaded": true`
- [ ] `/version` shows the tag you meant to ship
- [ ] One real example gives a sensible answer
- [ ] The golden set test passes against the same tag
- [ ] The logs hold no personal data

## Roll back

1. Set `MODEL_VERSION` back to the last good tag, then restart the API or the Space.
2. If the code is at fault, run the previous Docker image tag, or revert the commit and upload the
   Space again.
3. Check `/version` and one real example.
4. Open a `bug` issue: what broke, how we noticed, and which golden row would have caught it.

Last good version: TODO
