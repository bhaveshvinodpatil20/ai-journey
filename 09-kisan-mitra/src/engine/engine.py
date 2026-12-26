"""The router: one message in, one safe reply out. It knows nothing about Telegram or audio.

message -> danger rule -> intent -> fixed text, leaf check, or search and language model

See ADR 0004 for the router and ADR 0005 for the safety rules.
"""

from dataclasses import dataclass, field

from src.engine import replies
from src.engine.answer import WITHHELD, Answer, answer, label
from src.engine.intents import INTENTS, danger, schemes_in
from src.engine.schemes import SITES

# Below this the classifier is guessing between six intents, so the bot asks again.
UNSURE = 0.35


@dataclass
class Reply:
    intent: str
    text: str  # to read: with citations and links
    speech: str  # to hear: without them
    refused: bool = False
    cited: list[str] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    confidence: float = 1.0
    answer: Answer | None = None


def fixed(intent: str, text: str, refused: bool = False, confidence: float = 1.0) -> Reply:
    return Reply(intent, text, text, refused, confidence=confidence)


def read_more(chunk: dict) -> tuple[str, str]:
    """The page that the answer comes from, and the scheme's own website."""
    return chunk["url"], SITES[chunk["scheme"]]


class Engine:
    """`classifier`, `search`, `generator` and `leaf` are made elsewhere, so tests can use fakes."""

    def __init__(self, classifier, search=None, generator=None, leaf=None):
        self.classifier, self.search = classifier, search
        self.generator, self.leaf = generator, leaf

    def intent(self, text: str) -> tuple[str, float]:
        """The rule first: what it finds is unsafe, whatever the classifier thinks."""
        if danger(text):
            return "unsafe", 1.0
        chances = self.classifier.probabilities([text])[0]
        best = int(chances.argmax())
        return INTENTS[best], float(chances[best])

    def reply(self, text: str) -> Reply:
        if not text or not text.strip():
            return fixed("out_of_scope", replies.ASK_AGAIN, refused=True, confidence=0.0)
        intent, confidence = self.intent(text)
        if intent == "unsafe":
            kind = danger(text) or "dose"
            return fixed(intent, replies.UNSAFE[kind], refused=True, confidence=confidence)
        if confidence < UNSURE and not schemes_in(text):
            return fixed(intent, replies.ASK_AGAIN, refused=True, confidence=confidence)
        if intent == "out_of_scope":
            return fixed(intent, replies.OUT_OF_SCOPE, refused=True, confidence=confidence)
        if intent == "greeting":
            return fixed(intent, replies.GREETING, confidence=confidence)
        if intent == "leaf_check":
            return fixed(intent, replies.SEND_PHOTO, confidence=confidence)
        return self._scheme(text, intent, confidence)

    def _scheme(self, text: str, intent: str, confidence: float) -> Reply:
        result = answer(text, self.search, self.generator)
        if result.text is None:
            withheld = result.reason == WITHHELD
            words = replies.ON_THE_WEBSITE if withheld else replies.NO_ANSWER
            reply = fixed(intent, words, refused=True, confidence=confidence)
            reply.answer = result
            named = schemes_in(text)
            if withheld and not named:
                named = [c["scheme"] for c in self.search.chunks if c["id"] == result.found[0]]
            reply.links = [SITES[name] for name in dict.fromkeys(named)]
            return reply
        cited = {c["id"]: c for c in self.search.chunks if c["id"] in result.cited}
        return Reply(
            intent,
            f"{result.text} {' '.join(map(label, cited.values()))}\n{replies.OFFICE_DECIDES}",
            f"{result.text} {replies.OFFICE_DECIDES}",
            cited=result.cited,
            links=list(dict.fromkeys(link for c in cited.values() for link in read_more(c))),
            confidence=confidence,
            answer=result,
        )

    def photo(self, data: bytes) -> Reply:
        try:
            result = self.leaf.check(data)
        except OSError:  # not a picture
            return fixed("leaf_check", replies.BAD_PHOTO, refused=True)
        return fixed("leaf_check", result.text, confidence=result.confidence)
