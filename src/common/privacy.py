"""Privacy-safe logging: mask emails, phone numbers and names before they are written.

Emails and phone numbers are matched by shape. Names are harder, so only two cases are
masked: names after a title or an introduction ("Mr Rao", "my name is Asha", "मेरा नाम आशा है")
and any names you pass in. Anything else gets through, so never log raw user input on purpose.
"""

import logging
import re
from collections.abc import Iterable

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# \d also matches Devanagari digits, so ९८७६५४३२१० is masked too.
PHONE = re.compile(
    r"(?<![\w.])(?:"
    r"(?:(?:\+?91|0)[\s-]?)?[6-9६-९](?:[\s-]?\d){9}"  # Indian mobile
    r"|0\d{2,4}[\s-]\d{3,4}[\s-]?\d{3,4}"  # Indian landline with area code
    r"|\+\d(?:[\s-]?\d){7,14}"  # any other country
    r")(?!\w)"
)
# A word that may hold Devanagari vowel signs, which \w does not match.
_WORD = r"[^\W\d_][\w\u0900-\u0963'-]*"
TITLED_NAME = re.compile(
    rf"\b((?:Mr|Mrs|Ms|Dr|Shri|Smt)\.?\s+|(?:श्रीमती|श्री|डॉ\.?)\s+){_WORD}(?:\s+[A-Z]{_WORD})?"
)
INTRODUCED_NAME = re.compile(rf"((?i:\bmy name is)\s+|मेरा नाम\s+){_WORD}(?:\s+[A-Z]{_WORD})?")


def redact(text: str, names: Iterable[str] = ()) -> str:
    """Return text with emails, phone numbers and recognisable names masked."""
    text = EMAIL.sub("[EMAIL]", text)
    text = PHONE.sub("[PHONE]", text)
    text = INTRODUCED_NAME.sub(r"\1[NAME]", text)
    text = TITLED_NAME.sub(r"\1[NAME]", text)
    for name in names:
        if name.strip():
            text = re.sub(rf"(?<!\w){re.escape(name.strip())}(?!\w)", "[NAME]", text, flags=re.I)
    return text


class RedactingFormatter(logging.Formatter):
    """Masks the finished log line, so arguments and tracebacks are covered too."""

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def get_logger(name: str, level: int | str = logging.INFO) -> logging.Logger:
    """Return a logger whose output is always redacted."""
    logger = logging.getLogger(name)
    if not any(isinstance(h.formatter, RedactingFormatter) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(RedactingFormatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger.addHandler(handler)
        logger.propagate = False  # the root logger would print an unmasked copy
    logger.setLevel(level)
    return logger
