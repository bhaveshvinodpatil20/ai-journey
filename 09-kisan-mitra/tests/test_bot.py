"""The bot against a stand-in for Telegram and a stand-in for the gateway."""

import asyncio
import base64
import threading

import pytest
from bot import texts
from bot.gateway import GatewayError
from bot.main import make
from tests.fake_telegram import FakeTelegram

ANSWER = {
    "intent": "scheme_info", "text": "जवाब [KCC, 34]", "heard": "", "refused": False,
    "voice": base64.b64encode(b"OggS-voice").decode(), "links": ["https://www.rbi.org.in/"],
    "cited": ["KCC, 34"], "seconds": {}, "request_id": "0123456789abcdef",
}  # fmt: skip


class Gateway:
    def __init__(self):
        self.calls, self.error, self.answer, self.lines = [], None, dict(ANSWER), 2

    async def _do(self, *call):
        self.calls.append(call)
        if self.error:
            raise self.error

    async def ask(self, user, kind, data):
        await self._do("ask", user, kind, data)
        return self.answer

    async def feedback(self, user, request_id, helpful):
        await self._do("feedback", user, request_id, helpful)

    async def forget(self, user):
        await self._do("forget", user)
        return self.lines

    async def close(self):
        pass


@pytest.fixture
def talk():
    """A running bot: `talk.say(...)` is the farmer, `talk.wait(...)` is what the bot sent."""
    telegram, gateway = FakeTelegram(files={"note": b"OggS-note", "leaf": b"JPEG"}), Gateway()
    ready, loop = threading.Event(), asyncio.new_event_loop()
    stop = asyncio.Event()

    async def run():
        app = make("1:TEST", gateway, api=telegram.url)
        async with app:
            await app.start()
            await app.updater.start_polling(poll_interval=0)
            ready.set()
            await stop.wait()
            await app.updater.stop()
            await app.stop()

    thread = threading.Thread(target=lambda: loop.run_until_complete(run()), daemon=True)
    thread.start()
    assert ready.wait(15)
    telegram.gateway = gateway
    yield telegram
    loop.call_soon_threadsafe(stop.set)
    thread.join(15)
    telegram.close()


def test_start_says_what_is_stored_and_how_to_delete(talk):
    talk.say(text="/start")
    text = talk.wait("sendMessage")[0]["text"]
    assert text == texts.consent() and "14 दिन" in text and "/delete" in text
    assert texts.consent(True) != texts.consent(False)


def test_a_text_question_gets_text_and_a_voice_note(talk):
    talk.say(text="/start")
    talk.wait("sendMessage")  # the bot handles messages side by side, so the answer could overtake
    talk.say(text="केसीसी क्या है?")
    voice = talk.wait("sendVoice")[0]
    assert voice["voice"] == b"OggS-voice" and "1:0123456789abcdef" in voice["reply_markup"]
    assert talk.gateway.calls == [("ask", 777001, "text", "केसीसी क्या है?")]
    sent = [m["text"] for m in talk.wait("sendMessage", 2)]
    assert sent[0] == texts.consent()
    assert "जवाब [KCC, 34]" in sent[1] and "rbi.org.in" in sent[1]


def test_a_voice_note_goes_to_the_gateway_and_we_show_what_we_heard(talk):
    talk.gateway.answer["heard"] = "केसीसी क्या है"
    talk.say(voice={"file_id": "note", "file_unique_id": "n", "duration": 4})
    sent = talk.wait("sendMessage", 2)  # they skipped /start, so the consent text comes first
    assert sent[0]["text"] == texts.consent() and "मैंने सुना: केसीसी क्या है" in sent[1]["text"]
    assert talk.gateway.calls == [("ask", 777001, "voice", b"OggS-note")]


def test_a_photo(talk):
    sizes = [("small", 320), ("leaf", 1280), ("huge", 2560)]
    talk.say(
        photo=[
            {"file_id": name, "file_unique_id": name, "width": side, "height": side}
            for name, side in sizes
        ]
    )
    talk.wait("sendVoice")
    assert talk.gateway.calls == [("ask", 777001, "photo", b"JPEG")]


@pytest.mark.parametrize(
    ("message", "reply"),
    [
        (
            {"voice": {"file_id": "n", "file_unique_id": "n", "duration": 31}},
            texts.VOICE_TOO_LONG,
        ),
        ({"text": "क" * 501}, texts.TEXT_TOO_LONG),
        ({"location": {"latitude": 1.0, "longitude": 1.0}}, texts.OTHER_KIND),
    ],
)
def test_what_costs_no_gpu_time(talk, message, reply):
    talk.say(**message)
    assert talk.wait("sendMessage")[0]["text"] == reply and talk.gateway.calls == []


@pytest.mark.parametrize(
    ("error", "words"),
    [
        (GatewayError("quota"), "आज के जवाब पूरे"),
        (GatewayError("timeout"), "बहुत देर"),
        (GatewayError("rate", 20), "थोड़ा रुककर"),
        (GatewayError("rate", 9000), "कल फिर"),
        (GatewayError("something new"), "गड़बड़"),
        (RuntimeError("crash"), "गड़बड़"),
    ],
)
def test_errors_are_in_hindi(talk, error, words):
    talk.gateway.error = error
    talk.say(text="नमस्ते")
    assert words in talk.wait("sendMessage", 2)[1]["text"]


def test_the_thumbs(talk):
    talk.press("0:0123456789abcdef")
    assert talk.wait("answerCallbackQuery")[0]["text"] == texts.THANKS
    talk.wait("editMessageReplyMarkup")
    assert talk.gateway.calls == [("feedback", 777001, "0123456789abcdef", False)]


def test_delete(talk):
    talk.say(text="/delete")
    assert talk.wait("sendMessage")[0]["text"] == texts.DELETED
    talk.gateway.lines = 0
    talk.say(text="/delete")
    assert talk.wait("sendMessage", 2)[1]["text"] == texts.NOTHING_TO_DELETE
    talk.gateway.error = GatewayError("unavailable")
    talk.say(text="/delete")
    assert "मिटा दी" not in talk.wait("sendMessage", 3)[2]["text"]
