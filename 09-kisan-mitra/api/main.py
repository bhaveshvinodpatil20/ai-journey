"""The gateway of Kisan Mitra: keys, limits, logs and timing around the models.

python -m api                     # the models run on the Space
python -m api --local --private   # the models run here, with every section
"""

import asyncio
import hmac
import time
import uuid
from contextlib import asynccontextmanager, suppress

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from api.backends import BackendError, LocalBackend, SpaceBackend
from api.limits import RateLimiter
from api.metrics import summary
from api.settings import Settings
from src.logs import LogStore
from src.privacy import user_code

VERSION = "0.2.0"
MAX_TEXT = 500  # characters
MAX_FILE = {"voice": 2_000_000, "photo": 8_000_000}  # bytes; 30 s of Opus is about 100 KB
MAX_BODY = 9_000_000
STATUS = {"quota": 503, "timeout": 504, "unavailable": 503}


class Problem(Exception):
    def __init__(self, status: int, code: str, retry_after: int = 0):
        self.status, self.code, self.retry_after = status, code, retry_after


class Feedback(BaseModel):
    request_id: str = Field(pattern=r"^[0-9a-f]{16}$")
    helpful: bool


def make_backend(settings: Settings):
    if settings.backend == "local":
        return LocalBackend(settings.index)
    if settings.backend != "space":
        raise ValueError(f"BACKEND is {settings.backend!r}, expected space or local")
    return SpaceBackend(settings.space, settings.hf_token, settings.timeout)


def create_app(settings: Settings, backend=None, store: LogStore | None = None) -> FastAPI:
    if not settings.api_keys or len(settings.user_salt) < 16:
        raise RuntimeError("API_KEYS or USER_SALT is missing: run `python -m api.keys` first")
    store = store or LogStore(settings.log_dir)
    limiter = RateLimiter(settings.per_minute, settings.per_day)

    async def purge_every_day():
        while True:
            if gone := await run_in_threadpool(store.purge):
                store.write("purge", files=gone)
            await asyncio.sleep(6 * 3600)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.backend = backend or make_backend(settings)
        cleaner = asyncio.create_task(purge_every_day())
        store.write("start", backend=app.state.backend.name, version=VERSION)
        yield
        cleaner.cancel()
        with suppress(asyncio.CancelledError):
            await cleaner

    app = FastAPI(title="Kisan Mitra gateway", version=VERSION, lifespan=lifespan)

    @app.middleware("http")
    async def give_an_id(request: Request, call_next):
        request.state.id = uuid.uuid4().hex[:16]
        size = request.headers.get("content-length", "")
        if request.method == "POST" and not (size.isdigit() and int(size) <= MAX_BODY):
            response = problem(request, Problem(413 if size.isdigit() else 411, "too_large"))
        else:
            try:
                response = await call_next(request)
            except Exception as error:  # the type only: a message can hold what the farmer said
                store.write(
                    "error", request_id=request.state.id, status=500, error=type(error).__name__
                )
                response = problem(request, Problem(500, "internal"), log=False)
        response.headers["X-Request-ID"] = request.state.id
        return response

    def problem(request: Request, p: Problem, log: bool = True) -> JSONResponse:
        if log:
            store.write(
                "rejected",
                request_id=request.state.id,
                status=p.status,
                error=p.code,
                user=getattr(request.state, "user", None),
            )
        headers = {"Retry-After": str(p.retry_after)} if p.retry_after else None
        body = {"error": p.code, "request_id": request.state.id}
        return JSONResponse(body, p.status, headers)

    @app.exception_handler(Problem)
    async def on_problem(request: Request, p: Problem):
        return problem(request, p)

    @app.exception_handler(RequestValidationError)
    async def on_invalid(request: Request, _):  # never send the input back or log it
        return problem(request, Problem(422, "invalid"))

    @app.exception_handler(HTTPException)
    async def on_http(request: Request, error: HTTPException):
        code = {404: "not_found", 405: "wrong_method"}.get(error.status_code, "invalid")
        return problem(request, Problem(error.status_code, code), log=False)

    def client(x_api_key: str = Header("")) -> str:
        found = ""
        for key, name in settings.api_keys.items():  # always all of them, in constant time
            if hmac.compare_digest(key.encode(), x_api_key.encode()):
                found = name
        if not found:
            raise Problem(401, "key")
        return found

    def user(
        request: Request, name: str = Depends(client), x_user: str = Header("", max_length=64)
    ) -> str:
        """A code for the person behind the request. The number itself goes no further than here."""
        request.state.user = user_code(name, x_user or "-", settings.user_salt)
        return request.state.user

    @app.get("/health")
    async def health(request: Request, deep: bool = False) -> dict:
        """`?deep=1` also asks whether the models can be reached."""
        state = {"status": "ok", "backend": request.app.state.backend.name}
        if deep:
            state["models"] = await run_in_threadpool(request.app.state.backend.reachable)
        return state

    @app.get("/version")
    def version(request: Request) -> dict:
        return {
            "version": VERSION,
            "commit": settings.commit,
            "backend": request.app.state.backend.name,
            "index": settings.index if settings.backend == "local" else "public",
            "space": settings.space if settings.backend == "space" else None,
        }

    @app.get("/metrics")
    def metrics(_: str = Depends(client)) -> dict:
        """Numbers from the logs of the last 14 days. Nothing in it is about one person."""
        return summary(store.rows())

    @app.post("/ask")
    async def ask(request: Request, who: str = Depends(user)) -> dict:
        """A form with exactly one of `text`, `voice` or `photo`; `speak=0` for no voice."""
        if seconds := limiter.wait(who):
            raise Problem(429, "rate", seconds)
        kind, data, speak = await read_question(request)
        start = time.perf_counter()
        row = {"request_id": request.state.id, "user": who, "kind": kind}
        try:
            answer = await run_in_threadpool(request.app.state.backend.ask, kind, data, speak)
        except BackendError as error:
            took = round(time.perf_counter() - start, 3)
            status = STATUS[error.code]
            store.write(
                "ask",
                **row,
                status=status,
                error=error.code,
                cause=type(error.__cause__).__name__,  # not its text, which could hold a question
                seconds={"total": took},
            )
            body = {"error": error.code, "request_id": request.state.id}
            return JSONResponse(body, status)
        total = time.perf_counter() - start
        # What is left is the way to the Space and the wait for a GPU.
        steps = dict(answer["seconds"])
        steps["wait"] = round(max(0.0, total - sum(steps.values())), 3)
        steps["total"] = round(total, 3)
        if settings.log_questions:
            row["question"] = answer["heard"] or (data.decode() if kind == "text" else "")
        store.write(
            "ask",
            **row,
            status=200,
            intent=answer["intent"],
            refused=answer["refused"],
            cited=answer["cited"],
            seconds=steps,
        )
        return {**answer, "seconds": steps, "request_id": request.state.id}

    async def read_question(request: Request) -> tuple[str, bytes, bool]:
        async with request.form(max_files=1, max_fields=3) as form:
            given = [k for k in ("text", "voice", "photo") if form.get(k)]
            if len(given) != 1:
                raise Problem(422, "invalid")
            kind, value = given[0], form[given[0]]
            speak = str(form.get("speak", "1")) != "0"
            if kind == "text":
                if not isinstance(value, str) or not value.strip():
                    raise Problem(422, "invalid")
                if len(value) > MAX_TEXT:
                    raise Problem(413, "too_large")
                return kind, value.strip().encode(), speak
            if isinstance(value, str):
                raise Problem(422, "invalid")
            data = await value.read(MAX_FILE[kind] + 1)
            if len(data) > MAX_FILE[kind]:
                raise Problem(413, "too_large")
            if not data:
                raise Problem(422, "invalid")
            return kind, data, speak

    @app.post("/feedback")
    def feedback(request: Request, body: Feedback, who: str = Depends(user)) -> dict:
        store.write(
            "feedback",
            request_id=request.state.id,
            about=body.request_id,
            user=who,
            helpful=body.helpful,
        )
        return {"saved": True}

    @app.delete("/me")
    def forget(request: Request, x_user: str = Header(""), who: str = Depends(user)) -> dict:
        """Take every log line of this user out. The note that is left says how many, not who."""
        if not x_user:
            raise Problem(422, "invalid")
        lines = store.delete_user(who)
        store.write("delete", request_id=request.state.id, lines=lines)
        return {"deleted": lines}

    return app
