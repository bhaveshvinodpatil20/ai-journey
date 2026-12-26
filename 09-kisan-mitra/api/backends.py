"""Where the models run: on the Space, or in this process with --local.

Both give the same dictionary, so the rest of the gateway doesn't know which one it talks to:

    {"intent", "text", "voice" (base64 OGG), "heard", "refused", "cited", "links", "seconds"}
"""

import base64
import threading

from src.contract import FIELDS, to_dict


class BackendError(Exception):
    """`code`: quota, timeout or unavailable. The bot has a Hindi sentence for each."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class SpaceBackend:
    name = "space"

    def __init__(self, space: str, token: str = "", timeout: float = 90.0, client=None):
        self.space, self.token, self.timeout = space, token, timeout
        self.client, self.lock = client, threading.Lock()

    def connect(self):
        with self.lock:
            if self.client is None:
                from gradio_client import Client

                self.client = Client(self.space, token=self.token or None, verbose=False)
            return self.client

    def ask(self, kind: str, data: bytes, speak: bool = True) -> dict:
        payload = data.decode("utf-8") if kind == "text" else base64.b64encode(data).decode()
        job = None
        try:
            job = self.connect().submit(kind, payload, speak, api_name="/ask")
            result = job.result(timeout=self.timeout)
        except TimeoutError as error:
            if job:
                job.cancel()
            raise BackendError("timeout") from error
        except Exception as error:  # gradio_client raises many kinds, and none is documented
            if "quota" in str(error).lower():
                raise BackendError("quota") from error
            self.client = None  # connect again next time: the Space may have restarted
            raise BackendError("unavailable") from error
        if not isinstance(result, dict) or not FIELDS <= result.keys():
            raise BackendError("unavailable")
        return result

    def reachable(self) -> bool:
        try:
            self.connect()
        except Exception:
            return False
        return True


class LocalBackend:
    """The same engine on this computer, for one question at a time."""

    name = "local"

    def __init__(self, index: str, mitra=None):
        if mitra is None:
            from src.pipeline import KisanMitra

            mitra = KisanMitra.load(index=index)
        self.mitra, self.lock = mitra, threading.Lock()

    def ask(self, kind: str, data: bytes, speak: bool = True) -> dict:
        try:
            with self.lock:
                question = data.decode("utf-8") if kind == "text" else data
                return to_dict(self.mitra.respond(question, kind, speak))
        except Exception as error:
            raise BackendError("unavailable") from error

    def reachable(self) -> bool:
        return True
