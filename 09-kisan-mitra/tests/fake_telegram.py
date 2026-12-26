"""A stand-in for Telegram, so that the bot can be tested without a token and without a network.

It speaks the small part of the Bot API that our bot uses. In the tests it runs in this process; in
`docker-compose.test.yml` it is a container that plays one farmer and prints what the bot sent back.
"""

import json
import re
import sys
import threading
import time
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl

USER = {"id": 777001, "is_bot": False, "first_name": "Test"}
CHAT = {"id": 777001, "type": "private"}


class FakeTelegram:
    def __init__(self, port: int = 0, files: dict[str, bytes] | None = None, host="127.0.0.1"):
        self.files, self.updates, self.sent = files or {}, [], []
        self.changed = threading.Condition()
        self.server = ThreadingHTTPServer((host, port), self._handler())
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()

    def say(self, **content) -> None:
        """One message from the farmer, for example say(text="नमस्ते")."""
        message = {"message_id": len(self.updates) + 1, "date": int(time.time()), "chat": CHAT}
        if content.get("text", "").startswith("/"):
            size = len(content["text"])
            content["entities"] = [{"type": "bot_command", "offset": 0, "length": size}]
        self._update(message=message | {"from": USER} | content)

    def press(self, data: str) -> None:
        message = {"message_id": 1, "date": int(time.time()), "chat": CHAT, "text": "x"}
        query = {"id": "1", "from": USER, "chat_instance": "1", "data": data, "message": message}
        self._update(callback_query=query)

    def _update(self, **update) -> None:
        with self.changed:
            self.updates.append({"update_id": len(self.updates) + 1, **update})
            self.changed.notify_all()

    def wait(self, method: str, count: int = 1, seconds: float = 10) -> list[dict]:
        """What the bot sent with this method, as soon as it has sent `count`."""

        def got():
            return [fields for name, fields in self.sent if name == method]

        with self.changed:
            if not self.changed.wait_for(lambda: len(got()) >= count, seconds):
                raise TimeoutError(f"{method}: {len(got())} of {count}")
            return got()

    def _answer(self, method: str, fields: dict):
        if method == "getMe":
            return USER | {"is_bot": True, "username": "kisan_test_bot"}
        if method == "getUpdates":
            offset = int(fields.get("offset", 0))
            with self.changed:
                self.changed.wait_for(
                    lambda: any(u["update_id"] >= offset for u in self.updates), 0.1
                )
                return [u for u in self.updates if u["update_id"] >= offset]
        if method == "getFile":
            name = fields["file_id"]
            return {"file_id": name, "file_unique_id": name, "file_path": name}
        with self.changed:
            self.sent.append((method, fields))
            self.changed.notify_all()
        if method in ("sendMessage", "sendVoice", "editMessageReplyMarkup"):
            return {"message_id": 1000, "date": int(time.time()), "chat": CHAT, "text": "x"}
        return True

    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self._reply(fake.files.get(self.path.rsplit("/", 1)[-1], b""))

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                fields = read_form(self.headers.get("Content-Type", ""), body)
                result = fake._answer(self.path.rsplit("/", 1)[-1], fields)
                self._reply(json.dumps({"ok": True, "result": result}).encode())

            def _reply(self, data: bytes):
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass

        return Handler

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def read_form(kind: str, body: bytes) -> dict:
    if not kind.startswith("multipart/"):
        return dict(parse_qsl(body.decode("utf-8")))
    parts = BytesParser().parsebytes(f"Content-Type: {kind}\r\n\r\n".encode() + body)
    return {
        part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
        if part.get_filename()
        else part.get_payload(decode=True).decode("utf-8")
        for part in parts.get_payload()
    }


def main() -> None:
    """One farmer: /start, a question in text, one by voice, a photo, 👍, /delete."""
    sys.stdout.reconfigure(encoding="utf-8")
    folder = Path("/files")
    files = {p.name: p.read_bytes() for p in folder.iterdir()} if folder.exists() else {}
    fake = FakeTelegram(8081, files, host="0.0.0.0")
    fake.say(text="/start")
    print("start ->", fake.wait("sendMessage", 1, 120)[-1]["text"][:60], "...", flush=True)
    questions = [("text", {"text": "केसीसी के लिए कौन से कागज़ लगते हैं?"})]
    if "voice.ogg" in files:
        note = {"file_id": "voice.ogg", "file_unique_id": "v", "duration": 4}
        questions.append(("voice", {"voice": note}))
    if "leaf.jpg" in files:
        size = {"file_id": "leaf.jpg", "file_unique_id": "p", "width": 640, "height": 480}
        questions.append(("photo", {"photo": [size]}))
    for i, (kind, content) in enumerate(questions, start=1):
        start = time.perf_counter()
        fake.say(**content)
        text = fake.wait("sendMessage", i + 1, 150)[-1]["text"]
        voices = [f for name, f in fake.sent if name == "sendVoice"]
        print(f"{kind} -> {time.perf_counter() - start:.1f} s:", text, flush=True)
        time.sleep(2)
        voices = [f for name, f in fake.sent if name == "sendVoice"]
        size = len(voices[-1]["voice"]) if voices else 0
        print(f"   voice notes so far: {len(voices)}, the last has {size} bytes", flush=True)
    if voices:
        up = re.search(r"1:[0-9a-f]{16}", voices[-1]["reply_markup"])[0]
        fake.press(up)
        print("👍 ->", fake.wait("answerCallbackQuery", 1, 30)[-1]["text"], flush=True)
    fake.say(text="/delete")
    print("/delete ->", fake.wait("sendMessage", len(questions) + 2, 30)[-1]["text"], flush=True)
    print("DONE", flush=True)
    time.sleep(3600)


if __name__ == "__main__":
    main()
