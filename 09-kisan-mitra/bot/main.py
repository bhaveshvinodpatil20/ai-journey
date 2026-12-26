"""The Telegram bot: voice notes, photos and text in, Hindi text and a Hindi voice note out.

    python -m bot        # needs TELEGRAM_BOT_TOKEN and BOT_API_KEY in .env, and the gateway running

It asks Telegram for new messages (long polling), so the laptop needs no public address (ADR 0002).
It keeps nothing: the Telegram number of a person goes to the gateway, which turns it into a code.
"""

import asyncio
import base64
import contextlib
import logging
import os
import tempfile
import time
from pathlib import Path

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, LinkPreviewOptions, Update
from telegram.constants import ChatAction
from telegram.error import TelegramError
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from bot import texts
from bot.gateway import Gateway, GatewayError
from common import get_logger

MAX_SECONDS, MAX_TEXT = 30, 500
MAX_PHOTO = 8_000_000
PHOTO_SIDE = 1280  # the leaf model looks at 224 x 224, so a small copy is enough
ALIVE = Path(tempfile.gettempdir()) / "kisan-mitra-bot-alive"

log = get_logger("kisan-mitra.bot")


def buttons(request_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("👍", callback_data=f"1:{request_id}"),
                InlineKeyboardButton("👎", callback_data=f"0:{request_id}"),
            ]
        ]
    )


class Bot:
    def __init__(self, gateway: Gateway, keeps_questions: bool = False):
        self.gateway, self.consent = gateway, texts.consent(keeps_questions)
        # Who has seen the consent text since the start. After a restart they see it once more.
        self.informed: set[int] = set()

    def add_to(self, app: Application) -> None:
        private = filters.ChatType.PRIVATE & filters.UpdateType.MESSAGE
        app.add_handler(CommandHandler(["start", "help"], self.start, private))
        app.add_handler(CommandHandler("delete", self.delete, private))
        app.add_handler(MessageHandler(private & (filters.VOICE | filters.AUDIO), self.voice))
        app.add_handler(
            MessageHandler(private & (filters.PHOTO | filters.Document.IMAGE), self.photo)
        )
        app.add_handler(MessageHandler(private & filters.TEXT & ~filters.COMMAND, self.text))
        app.add_handler(MessageHandler(private, self.other))
        app.add_handler(CallbackQueryHandler(self.feedback, r"^[01]:[0-9a-f]{16}$"))
        app.add_error_handler(self.failed)

    async def start(self, update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
        self.informed.add(update.effective_user.id)
        await update.message.reply_text(self.consent)

    async def delete(self, update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user.id
        try:
            gone = await self.gateway.forget(user)
        except GatewayError as error:  # never say "deleted" when it isn't
            await update.message.reply_text(texts.error(error.code, error.retry_after))
            return
        self.informed.discard(user)
        await update.message.reply_text(texts.DELETED if gone else texts.NOTHING_TO_DELETE)

    async def text(self, update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
        if len(update.message.text) > MAX_TEXT:
            await update.message.reply_text(texts.TEXT_TOO_LONG)
            return
        await self.answer(update, "text", update.message.text)

    async def voice(self, update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
        note = update.message.voice or update.message.audio
        if note.duration and int(_seconds(note.duration)) > MAX_SECONDS:
            await update.message.reply_text(texts.VOICE_TOO_LONG)
            return
        await self.answer(update, "voice", note)

    async def photo(self, update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
        if update.message.photo:  # Telegram sends the same photo in several sizes, smallest first
            sizes = update.message.photo
            fitting = [p for p in sizes if max(p.width, p.height) <= PHOTO_SIDE]
            picture = (fitting or sizes)[-1]
        else:
            picture = update.message.document
        if (picture.file_size or 0) > MAX_PHOTO:
            await update.message.reply_text(texts.error("too_large"))
            return
        await self.answer(update, "photo", picture)

    async def other(self, update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
        await update.message.reply_text(texts.OTHER_KIND)

    async def answer(self, update: Update, kind: str, content) -> None:
        message, user = update.message, update.effective_user.id
        if user not in self.informed:  # they skipped /start
            self.informed.add(user)
            await message.reply_text(self.consent)
        async with busy(message):
            if kind != "text":
                file = await content.get_file()
                content = bytes(await file.download_as_bytearray())
            try:
                answer = await self.gateway.ask(user, kind, content)
            except GatewayError as error:
                log.warning("no answer: %s", error.code)
                await message.reply_text(texts.error(error.code, error.retry_after))
                return
        parts = [answer["text"]]
        if answer["heard"]:
            parts.insert(0, texts.HEARD.format(heard=answer["heard"]))
        if answer["links"]:
            parts.append(texts.LINKS.format(links=" ".join(answer["links"])))
        voice = base64.b64decode(answer["voice"])
        rate = buttons(answer["request_id"])
        # The buttons go under the last message, so that they are what the person sees.
        await message.reply_text(
            "\n\n".join(parts),
            link_preview_options=LinkPreviewOptions(is_disabled=True),
            reply_markup=None if voice else rate,
        )
        if voice:
            await message.reply_voice(voice, caption=texts.WAS_IT_HELPFUL, reply_markup=rate)

    async def feedback(self, update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        vote, _, request_id = query.data.partition(":")
        try:
            await self.gateway.feedback(update.effective_user.id, request_id, vote == "1")
        except GatewayError as error:
            await query.answer(texts.error(error.code, error.retry_after)[:200])
            return
        await query.answer(texts.THANKS)
        await query.edit_message_reply_markup(None)

    async def failed(self, update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
        # The type only. A Telegram error can hold the address with the token in it.
        log.error("failed: %s", type(context.error).__name__)
        if isinstance(update, Update) and update.message:
            with contextlib.suppress(TelegramError):
                await update.message.reply_text(texts.BROKEN)


def _seconds(duration) -> float:
    """A number, or a timedelta in newer versions of the library."""
    return duration.total_seconds() if hasattr(duration, "total_seconds") else duration


@contextlib.asynccontextmanager
async def busy(message):
    """Shows "recording a voice message ..." until the answer is there."""

    async def show():
        while True:
            with contextlib.suppress(TelegramError):
                await message.reply_chat_action(ChatAction.RECORD_VOICE)
            await asyncio.sleep(4)

    task = asyncio.create_task(show())
    try:
        yield
    finally:
        task.cancel()


async def heartbeat(app: Application) -> None:
    """Touch a file while Telegram answers. The health check of the container reads its age."""
    while True:
        try:
            await app.bot.get_me()
            ALIVE.touch()
        except TelegramError as error:
            log.warning("Telegram does not answer: %s", type(error).__name__)
        await asyncio.sleep(60)


def healthy(oldest: float = 200.0) -> bool:
    return ALIVE.exists() and time.time() - ALIVE.stat().st_mtime < oldest


def make(token: str, gateway: Gateway, keeps_questions: bool = False, api: str = "") -> Application:
    """`api`: another address than Telegram's, for the tests."""

    async def begin(app: Application) -> None:
        app.bot_data["heartbeat"] = asyncio.create_task(heartbeat(app))

    async def end(app: Application) -> None:
        app.bot_data["heartbeat"].cancel()
        await gateway.close()

    builder = Application.builder().token(token).concurrent_updates(8)
    if api:
        builder = builder.base_url(f"{api}/bot").base_file_url(f"{api}/file/bot")
    app = builder.post_init(begin).post_stop(end).build()
    Bot(gateway, keeps_questions).add_to(app)
    return app


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    # httpx writes every address at level INFO, and Telegram's hold the token.
    for name in ("httpx", "httpcore", "telegram"):
        logging.getLogger(name).setLevel(logging.CRITICAL)
    token, key = os.getenv("TELEGRAM_BOT_TOKEN", ""), os.getenv("BOT_API_KEY", "")
    if not token or not key:
        raise SystemExit("TELEGRAM_BOT_TOKEN or BOT_API_KEY is missing in .env (docs/RUNBOOK.md)")
    gateway = Gateway(os.getenv("GATEWAY_URL", "http://127.0.0.1:8000"), key)
    app = make(token, gateway, os.getenv("LOG_QUESTIONS") == "1", os.getenv("TELEGRAM_API", ""))
    ALIVE.unlink(missing_ok=True)
    log.info("the bot is starting")
    app.run_polling(allowed_updates=["message", "callback_query"])


if __name__ == "__main__":
    main()
