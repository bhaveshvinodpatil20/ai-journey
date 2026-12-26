"""Voice in, voice out: every model of Kisan Mitra in one object, and one message in one call.

On the Space all of it runs inside a single `@spaces.GPU` call. Each such call waits for a GPU and
costs quota, so four calls (listen, search, write, speak) would be slower and dearer than one: the
lesson of 06 Samvidhan Saathi. ZeroGPU wants the models on "cuda" when the app starts, so:

    mitra = KisanMitra.on_space(chunks, vectors)   # at import, outside the GPU call

    @spaces.GPU(duration=60)
    def respond(data, kind):
        return mitra.respond(data, kind)   # everything that needs a GPU happens in here

On a laptop with 4 GB the language model fills the GPU, and the small models run on the CPU.
"""

import time
from contextlib import contextmanager
from dataclasses import dataclass, field

from src.engine import replies
from src.engine.engine import Engine, Reply, fixed
from src.speech import tts
from src.speech.audio import AudioError, read_voice, to_voice
from src.speech.names import repair

BAD_AUDIO = {
    "unreadable": "यह आवाज़ नहीं खुली। कृपया फिर से बोलकर भेजिए।",
    "short": "आवाज़ बहुत छोटी है। कृपया अपना सवाल फिर से बोलिए।",
    "long": "कृपया अपना सवाल तीस सेकंड से कम में बोलिए।",
    "silent": "मुझे कुछ सुनाई नहीं दिया। कृपया फोन पास रखकर फिर से बोलिए।",
}


@dataclass
class Response:
    reply: Reply
    heard: str = ""  # personal data: show it to the farmer, never log it
    voice: bytes = b""  # OGG/Opus, ready for a voice note
    seconds: dict[str, float] = field(default_factory=dict)

    def steps(self) -> dict[str, float]:
        """The same times under the names of our logs. Search and language model are "rag"."""
        steps = {}
        if "listen" in self.seconds:
            steps["asr"] = self.seconds["listen"]
        if "look" in self.seconds:
            steps["leaf"] = self.seconds["look"]
        if "think" in self.seconds:
            rag = self.reply.answer.seconds if self.reply.answer else 0.0
            steps["router"] = max(0.0, self.seconds["think"] - rag)
            if self.reply.answer:
                steps["rag"] = rag
        if "speak" in self.seconds:
            steps["tts"] = self.seconds["speak"]
        return {name: round(value, 3) for name, value in steps.items()}


class KisanMitra:
    def __init__(self, engine: Engine, listener=None, speaker=None):
        self.engine, self.listener, self.speaker = engine, listener, speaker

    @classmethod
    def load(
        cls,
        small: str = "cpu",
        four_bit: bool = True,
        index: str | None = None,
        chunks: list[dict] | None = None,
        vectors=None,
    ) -> "KisanMitra":
        """`small`: where everything except the language model runs. `index`: "public" or
        "private", see `src/engine/schemes.py`. `chunks` and `vectors`: an index made before."""
        from src.engine import schemes
        from src.engine.answer import Generator
        from src.engine.intents import E5
        from src.engine.leaf import LeafCheck
        from src.engine.search import Embedder, Reranker, Search
        from src.speech.asr import Listener

        embedder = Embedder(small)
        chunks = schemes.load(index) if chunks is None else chunks
        search = Search(chunks, embedder, Reranker(small), "hybrid+rerank", vectors)
        generator = Generator(four_bit=four_bit)
        engine = Engine(E5.load(embedder), search, generator, LeafCheck(small))
        return cls(engine, Listener(small), tts.Speaker(small))

    @classmethod
    def on_space(cls, chunks: list[dict], vectors) -> "KisanMitra":
        return cls.load(small="cuda", four_bit=False, chunks=chunks, vectors=vectors)

    def respond(self, data: bytes | str, kind: str = "voice", speak: bool = True) -> Response:
        """`kind`: "voice" (bytes of a voice note), "text" (a string) or "photo" (bytes)."""
        if kind not in ("voice", "text", "photo"):
            raise ValueError(f"unknown kind {kind!r}")
        seconds: dict[str, float] = {}

        @contextmanager
        def timed(step: str):
            start = time.perf_counter()
            yield
            seconds[step] = time.perf_counter() - start

        heard = ""
        if kind == "photo":
            with timed("look"):
                reply = self.engine.photo(data)
        else:
            try:
                if kind == "voice":
                    with timed("listen"):
                        heard = repair(self.listener.write_down(read_voice(data)))
                with timed("think"):
                    reply = self.engine.reply(heard if kind == "voice" else data)
            except AudioError as error:
                text = BAD_AUDIO.get(error.reason, replies.ASK_AGAIN)
                reply = fixed("out_of_scope", text, refused=True, confidence=0.0)
        voice = b""
        if speak and self.speaker:
            with timed("speak"):
                voice = to_voice(self.speaker.speak(reply.speech), tts.RATE)
        seconds["total"] = sum(seconds.values())
        return Response(reply, heard, voice, seconds)
