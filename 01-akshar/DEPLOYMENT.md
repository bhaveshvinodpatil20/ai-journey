# Deploying Akshar

## Settings

The API and the local Gradio app read the same environment variables. The public demo has one setting,
`VERSION` at the top of `web/app.js`.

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

## Publish the demo as a Hugging Face Space

The public demo, [ai-journey-india/akshar](https://huggingface.co/spaces/ai-journey-india/akshar), is a
static page in `web/`. It downloads the CNN from the Hub, at the tag in `web/app.js`, and runs it in the
browser with our own JavaScript. `tests/test_web.py` checks that it gives the same answers as the Python
code.

```powershell
Remove-Item build/space -Recurse -Force -ErrorAction SilentlyContinue
New-Item build/space -ItemType Directory -Force | Out-Null
Copy-Item web/* build/space
Copy-Item app/examples build/space -Recurse

hf repos create ai-journey-india/akshar --repo-type space --space-sdk static --exist-ok
hf upload ai-journey-india/akshar build/space . --repo-type space
```

To try it first, run `python -m http.server 8090` in `build/space` and open http://localhost:8090. Stop
the server before you build again: on Windows it keeps the folder locked.

**Why not Gradio?** Hugging Face now asks for a paid plan to host a Gradio Space (Team for an
organisation, PRO for a personal account; checked on 2026-12-17). Static Spaces are free. The Gradio app
in `app/` still runs locally, and its README has the settings for a Space if we ever pay for one.

What we gain: drawings never leave the phone, nothing has to wake up, and there is no server to look
after. What we lose: the feedback button, because there is nowhere to store the answers. People can
write in the Space's Community tab instead.

## Budget

Measured on 2026-12-16 on our laptop (8 cores, 16 threads, Windows), CPU only, with the CNN. The input
was a 1000 x 1000 picture, sent 200 times over HTTP, one at a time.

| | Budget | Measured |
|---|---|---|
| p95 latency of `/predict` | 200 ms | 32 ms in the API, 36 ms seen by the caller |
| One letter in the public demo, in the browser | none set | 60 to 90 ms on our laptop; not measured on a phone |
| First visit to the public demo | none set | about 1.3 MB to download |
| Cold start (start to `model_loaded: true`) | none set | 5 s, weights already downloaded |
| Model file | 5 MB | 1.18 MB |
| Docker image | none set | not built yet |
| Memory in use | none set | about 250 MB for the API, 690 MB for the Gradio app |

A small server has slower cores, so measure there too. The very first request takes about 0.1 s.

## Check after every deploy

- [ ] `/health` shows `"model_loaded": true`
- [ ] `/version` shows the tag you meant to ship
- [ ] One real example gives a sensible answer
- [ ] The golden set test passes against the same tag
- [ ] The logs hold no personal data

## Roll back

1. API: set `MODEL_VERSION` back to the last good tag and restart it. Demo: set `VERSION` in `web/app.js`
   back and upload the page again.
2. If the code is at fault, run the previous Docker image tag, or revert the commit and upload the
   Space again.
3. Check `/version` and one real example.
4. Open a `bug` issue: what broke, how we noticed, and which golden row would have caught it.

Last good version: `v0.1.0`, the first release (2026-12-17).
