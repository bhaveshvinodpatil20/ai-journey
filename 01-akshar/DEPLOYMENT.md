# Deploying Akshar

## Settings

The API and the demo app read the same environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_REPO` | empty | Hub repo, for example `ai-journey-india/akshar-cnn`, or a local folder such as `outputs/akshar-cnn`. Empty means "run without a model" |
| `MODEL_VERSION` | `main` | Hub tag. Always pin a tag such as `v0.1.0` outside development |
| `MODEL_FILE` | `model.safetensors` | File inside the Hub repo |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `MAX_UPLOAD_MB` | `10` | Larger uploads get a 413 error |
| `FEEDBACK_PATH` | `feedback.jsonl` | Where the demo app stores feedback |

## Publish a model version

Weights live on the Hub, never in git. The notebooks save them to `outputs/`. Check with
`hf auth whoami` that you are logged in, with write access to the `ai-journey-india` organisation.

```powershell
hf repos create ai-journey-india/akshar-cnn --exist-ok
hf upload ai-journey-india/akshar-cnn outputs/akshar-cnn/model.safetensors model.safetensors
hf upload ai-journey-india/akshar-cnn MODEL_CARD.md README.md
hf repos tag create ai-journey-india/akshar-cnn v0.1.0

hf repos create ai-journey-india/akshar-mlp-numpy --exist-ok
hf upload ai-journey-india/akshar-mlp-numpy outputs/akshar-mlp-numpy/model.safetensors model.safetensors
hf upload ai-journey-india/akshar-mlp-numpy MODEL_CARD_MLP.md README.md
hf repos tag create ai-journey-india/akshar-mlp-numpy v0.1.0
```

The weights file says which network it holds, so the app and the API can serve either repo.

## Run it locally

From this folder:

```powershell
$env:MODEL_REPO = "ai-journey-india/akshar-cnn"
$env:MODEL_VERSION = "v0.1.0"
uvicorn api.main:app --port 8000
```

```powershell
Invoke-RestMethod http://localhost:8000/health
curl.exe -F "file=@app/examples/1-ka.png" http://localhost:8000/predict
```

## Run it in Docker

From the repository root (CPU only):

```powershell
docker build -f 01-akshar/api/Dockerfile -t akshar-api:v0.1.0 .
docker run --rm -p 8000:8000 -e MODEL_REPO=ai-journey-india/akshar-cnn -e MODEL_VERSION=v0.1.0 akshar-api:v0.1.0
```

## Run the demo as a Hugging Face Space

From this folder. The Space needs its own layout, so collect the files first:

```powershell
Remove-Item build/space -Recurse -Force -ErrorAction SilentlyContinue
New-Item build/space -ItemType Directory -Force | Out-Null
Copy-Item app/README.md, app/requirements.txt build/space
Copy-Item app, src build/space -Recurse
Copy-Item ../src/common build/space/common -Recurse
# A free Space has no GPU: take the small CPU build of PyTorch.
$cpu = "--extra-index-url https://download.pytorch.org/whl/cpu"
Set-Content build/space/requirements.txt (@($cpu) + (Get-Content app/requirements.txt))

hf repos create ai-journey-india/akshar --repo-type space --space-sdk gradio --exist-ok
hf spaces variables add ai-journey-india/akshar -e MODEL_REPO=ai-journey-india/akshar-cnn -e MODEL_VERSION=v0.1.0
hf upload ai-journey-india/akshar build/space . --repo-type space --exclude "**/__pycache__/**"
```

`MODEL_REPO` and `MODEL_VERSION` are also under the Space's **Settings > Variables**. A free Space loses
its local files on restart, so download `feedback.jsonl` before you restart it.

## Budget

Measured on 2026-12-16 on our laptop (8 cores, 16 threads, Windows), CPU only, with the CNN. The input
was a 1000 x 1000 picture, sent 200 times over HTTP, one at a time.

| | Budget | Measured |
|---|---|---|
| p95 latency of `/predict` | 200 ms | 32 ms in the API, 36 ms seen by the caller |
| Cold start (start to `model_loaded: true`) | none set | 5 s, weights already downloaded |
| Model file | 5 MB | 1.18 MB |
| Docker image | none set | not built yet |
| Memory in use | none set | about 250 MB for the API, 690 MB for the demo |

A free Space has 2 slower cores, so measure it there too. The very first request takes about 0.1 s.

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

Last good version: none yet. `v0.1.0` is the first release.
