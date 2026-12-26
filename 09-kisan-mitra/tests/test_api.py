"""The gateway with a fake in the place of the models."""

import base64
import io
import json

import pytest
from fastapi.testclient import TestClient

from api import keys
from api.backends import BackendError, LocalBackend, SpaceBackend
from api.limits import RateLimiter
from api.main import create_app, make_backend
from api.metrics import page, percentile, summary
from api.settings import Settings, parse_keys
from src.engine.engine import fixed
from src.logs import LogStore
from src.pipeline import Response

KEY = "k" * 32
ANSWER = {
    "intent": "scheme_info", "text": "जवाब", "voice": base64.b64encode(b"OggS").decode(),
    "heard": "मेरा नंबर 9876543210 है", "refused": False, "cited": ["KCC, 34"], "links": [],
    "seconds": {"asr": 0.5, "router": 0.1, "rag": 1.0, "tts": 0.4},
}  # fmt: skip


class Backend:
    name = "fake"

    def __init__(self):
        self.asked, self.error = [], None

    def ask(self, kind, data, speak=True):
        self.asked.append((kind, data, speak))
        if self.error:
            raise self.error
        return dict(ANSWER)

    def reachable(self):
        return self.error is None


@pytest.fixture
def gateway(tmp_path):
    def make(**options):
        settings = Settings(api_keys={KEY: "bot"}, user_salt="s" * 32, **options)
        store, backend = LogStore(tmp_path, console=io.StringIO()), Backend()
        client = TestClient(create_app(settings, backend, store), raise_server_exceptions=False)
        client.headers |= {"X-API-Key": KEY, "X-User": "55501"}
        client.store, client.backend = store, backend
        return client

    return make


def test_health_and_version_need_no_key(gateway):
    with gateway() as client:
        del client.headers["X-API-Key"]
        assert client.get("/health").json() == {"status": "ok", "backend": "fake"}
        assert client.get("/health?deep=1").json()["models"] is True
        assert {"version", "commit", "backend"} <= client.get("/version").json().keys()


@pytest.mark.parametrize("key", ["", "wrong", KEY[:-1]])
@pytest.mark.parametrize(
    ("method", "path"),
    [("POST", "/ask"), ("GET", "/metrics"), ("POST", "/feedback"), ("DELETE", "/me")],
)
def test_everything_else_needs_a_key(gateway, key, method, path):
    with gateway() as client:
        response = client.request(method, path, headers={"X-API-Key": key}, data={"text": "x"})
        assert response.status_code == 401 and client.backend.asked == []


@pytest.mark.parametrize(
    ("send", "kind", "data"),
    [
        ({"data": {"text": " नमस्ते "}}, "text", "नमस्ते".encode()),
        ({"files": {"voice": ("v.ogg", b"OggS1")}}, "voice", b"OggS1"),
        ({"files": {"photo": ("p.jpg", b"JPEG")}, "data": {"speak": "0"}}, "photo", b"JPEG"),
    ],
)
def test_ask(gateway, send, kind, data):
    with gateway() as client:
        response = client.post("/ask", **send)
        body = response.json()
        assert response.status_code == 200 and body["text"] == "जवाब"
        assert client.backend.asked == [
            (kind, data, "data" not in send or "speak" not in send["data"])
        ]
        assert body["request_id"] == response.headers["X-Request-ID"]
        assert {"asr", "router", "rag", "tts", "wait", "total"} == body["seconds"].keys()


@pytest.mark.parametrize(
    ("send", "status"),
    [
        ({"data": {"speak": "1"}}, 422),
        ({"data": {"text": "   "}}, 422),
        ({"data": {"text": "x"}, "files": {"voice": b"y"}}, 422),
        ({"data": {"voice": "not a file"}}, 422),
        ({"data": {"text": "x" * 501}}, 413),
        ({"files": {"voice": b"x" * 2_000_001}}, 413),
        ({"files": {"photo": b"x" * 9_000_001}}, 413),
    ],
)
def test_what_we_do_not_accept(gateway, send, status):
    with gateway() as client:
        assert client.post("/ask", **send).status_code == status and client.backend.asked == []


@pytest.mark.parametrize("log_questions", [False, True])
def test_the_log_holds_no_personal_data(gateway, log_questions):
    with gateway(log_questions=log_questions) as client:
        client.post("/ask", files={"voice": b"OggS"})
        client.post("/ask", data={"text": "x"}, headers={"X-API-Key": "sk-secret-looking-key"})
        text = "".join(p.read_text("utf-8") for p in client.store.files())
        for secret in ("9876543210", "55501", KEY, "sk-secret", "जवाब"):
            assert secret not in text and secret not in client.store.console.getvalue()
        row = next(r for r in client.store.rows() if r["event"] == "ask")
        assert row["user"].startswith("u_") and row["seconds"]["asr"] == 0.5
        assert row.get("question") == ("मेरा नंबर [PHONE] है" if log_questions else None)


@pytest.mark.parametrize(
    ("code", "status"), [("quota", 503), ("timeout", 504), ("unavailable", 503)]
)
def test_backend_errors_have_a_code(gateway, code, status):
    with gateway() as client:
        client.backend.error = BackendError(code)
        response = client.post("/ask", data={"text": "x"})
        assert response.status_code == status and response.json()["error"] == code
        assert client.store.rows()[-1]["error"] == code


def test_a_crash_is_logged_without_its_message(gateway):
    with gateway() as client:
        client.backend.error = RuntimeError("मेरा राज़")
        response = client.post("/ask", data={"text": "x"})
        assert response.status_code == 500 and response.json()["error"] == "internal"
        assert client.store.rows()[-1]["error"] == "RuntimeError"
        assert "राज़" not in json.dumps(client.store.rows(), ensure_ascii=False)


def test_the_limit_is_for_each_user(gateway):
    with gateway(per_minute=2) as client:
        codes = [client.post("/ask", data={"text": "x"}).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        assert int(client.post("/ask", data={"text": "x"}).headers["Retry-After"]) > 0
        assert client.post("/ask", data={"text": "x"}, headers={"X-User": "2"}).status_code == 200


def test_the_limiter_forgets_after_its_window():
    now = [0.0]
    limiter = RateLimiter(2, 3, clock=lambda: now[0])
    assert [limiter.wait("a"), limiter.wait("a")] == [0, 0] and limiter.wait("a") == 61
    now[0] = 61
    assert limiter.wait("a") == 0
    now[0] = 200
    assert limiter.wait("a") > 80_000  # the limit for the day
    now[0] = 90_000
    assert limiter.wait("b") == 0 and "a" not in limiter.seen and limiter.wait("a") == 0


def test_delete_removes_this_user_and_nobody_else(gateway):
    with gateway() as client:
        client.post("/ask", data={"text": "x"})
        client.post("/ask", data={"text": "x"}, headers={"X-User": "2"})
        assert client.delete("/me").json() == {"deleted": 1}
        left = client.store.rows()
        assert sum(r["event"] == "ask" for r in left) == 1
        assert all("user" not in r for r in left if r["event"] == "delete")


def test_feedback(gateway):
    with gateway() as client:
        asked = client.post("/ask", data={"text": "x"}).json()["request_id"]
        assert client.post("/feedback", json={"request_id": asked, "helpful": True}).json()["saved"]
        assert client.post("/feedback", json={"request_id": "x", "helpful": 1}).status_code == 422
        numbers = client.get("/metrics").json()
        assert numbers["feedback"] == {"up": 1, "down": 0} and numbers["questions"] == 1


def test_the_gateway_does_not_start_without_secrets():
    for settings in (Settings(), Settings(api_keys={KEY: "bot"}, user_salt="short")):
        with pytest.raises(RuntimeError):
            create_app(settings)
    with pytest.raises(ValueError):
        make_backend(Settings(backend="moon"))
    assert KEY not in repr(Settings(api_keys={KEY: "bot"}))


def test_keys_can_be_changed_without_a_gap():
    first = keys.update("API_KEYS=\nBOT_API_KEY=\nUSER_SALT=\nHF_TOKEN=abc\n")
    old = keys.value(first, "BOT_API_KEY")
    both = keys.update(first, add="bot")
    new = keys.value(both, "BOT_API_KEY")
    assert parse_keys(keys.value(both, "API_KEYS")) == {old: "bot", new: "bot"}
    after = keys.update(both, drop_old="bot")
    assert parse_keys(keys.value(after, "API_KEYS")) == {new: "bot"}
    assert keys.value(after, "USER_SALT") == keys.value(first, "USER_SALT") != ""
    assert keys.value(after, "HF_TOKEN") == "abc"


@pytest.mark.parametrize("text", ["abc", "bot:short", ":" + KEY])
def test_bad_keys_are_refused(text):
    with pytest.raises(ValueError):
        parse_keys(text)


class Job:
    def __init__(self, result):
        self.value, self.cancelled = result, False

    def result(self, timeout):
        if isinstance(self.value, Exception):
            raise self.value
        return self.value

    def cancel(self):
        self.cancelled = True


@pytest.mark.parametrize(
    ("result", "code"),
    [
        (ANSWER, None),
        (RuntimeError("You have exceeded your free GPU quota"), "quota"),
        (TimeoutError(), "timeout"),
        (RuntimeError("Space is building"), "unavailable"),
        ({"text": "half an answer"}, "unavailable"),
    ],
)
def test_the_space(result, code):
    job, sent = Job(result), []

    class Client:
        def submit(self, *args, **options):
            sent.append((args, options))
            return job

    backend = SpaceBackend("someone/space", client=Client())
    if code is None:
        assert backend.ask("voice", b"OggS") == ANSWER
        assert sent == [(("voice", "T2dnUw==", True), {"api_name": "/ask"})]
        assert backend.ask("text", "नमस्ते".encode()) and sent[1][0][1] == "नमस्ते"
    else:
        with pytest.raises(BackendError) as error:
            backend.ask("voice", b"OggS")
        assert error.value.code == code and job.cancelled == (code == "timeout")


def test_the_local_backend_gives_the_same_fields():
    class Mitra:
        def respond(self, data, kind, speak):
            assert data == "नमस्ते"
            return Response(fixed("greeting", "नमस्ते!"), voice=b"OggS", seconds={"think": 0.2})

    answer = LocalBackend("public", Mitra()).ask("text", "नमस्ते".encode())
    assert answer.keys() == ANSWER.keys() and answer["seconds"] == {"router": 0.2}


def test_numbers_from_the_logs():
    assert percentile([3, 1, 2], 50) == 2 and percentile([1, 2], 95) == 2
    rows = [
        {"time": "2026-12-26T10", "event": "ask", "status": 200, "kind": "text", "user": "u_secret",
         "intent": "unsafe", "refused": True, "seconds": {"total": t}, "request_id": "abc"}
        for t in (1.0, 2.0, 9.0)
    ]  # fmt: skip
    rows.append({"time": "2026-12-26T11", "event": "ask", "status": 503, "kind": "voice",
                 "error": "quota", "seconds": {"total": 1}})  # fmt: skip
    numbers = summary(rows)
    assert numbers["latency_seconds"]["total"] == {"n": 3, "p50": 2.0, "p95": 9.0, "p99": 9.0}
    assert numbers["refusal_rate"] == 1.0 and numbers["error_rate"] == 0.25
    assert numbers["errors"] == {"quota": 1} and numbers["intents"] == {"unsafe": 3}
    for text in (json.dumps(numbers), page(numbers)):
        assert "u_secret" not in text and "abc" not in text
    assert "No answers yet" in page(summary([]))
