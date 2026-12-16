"""Inference API for Sadak Suraksha. Run from the project folder: uvicorn api.main:app"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, UploadFile

from common import get_logger, timed
from src.predictor import ModelNotReadyError, Predictor
from src.settings import Settings

settings = Settings.from_env()
log = get_logger("sadak-suraksha.api", settings.log_level)
predictor = Predictor(settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # A missing model is fine during development. Any other error stops the start-up,
    # so a bad release fails at once instead of serving errors.
    try:
        predictor.load()
        log.info("loaded %s at %s", settings.model_repo, settings.model_version)
    except ModelNotReadyError as exc:
        log.warning("running without a model: %s", exc)
    yield


app = FastAPI(title="Sadak Suraksha", lifespan=lifespan)


@app.middleware("http")
async def log_latency(request: Request, call_next):
    # Log the route and the time only, never the body: it may hold personal data.
    with timed("request") as t:
        response = await call_next(request)
    path = request.url.path
    log.info("%s %s -> %s in %.1f ms", request.method, path, response.status_code, t.ms)
    return response


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": predictor.ready}


@app.get("/version")
def version() -> dict:
    return {
        "model_repo": settings.model_repo,
        "model_version": settings.model_version,
        "model_file": settings.model_file,
    }


@app.post("/predict")
def predict(file: UploadFile) -> dict:
    limit = settings.max_upload_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"file is larger than {settings.max_upload_mb} MB")
    try:
        with timed("predict") as t:
            prediction = predictor.predict(data)
    except ModelNotReadyError as exc:
        raise HTTPException(503, str(exc)) from exc
    return {
        "prediction": prediction,
        "model_version": settings.model_version,
        "latency_ms": round(t.ms, 1),
    }
