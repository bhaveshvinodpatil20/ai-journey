"""What must never reach a log: phone numbers, Aadhaar-like numbers, bank accounts and names.

This adds to `common.redact`, which knows emails, phone numbers and names after a title. Farmers
also say numbers aloud, so a run of spoken digits ("नौ आठ सात ...") is masked too.

**Names are the weak spot:** only a name after an introduction or a title is found. That is why the
text of a question is not logged at all, unless somebody sets LOG_QUESTIONS=1.
"""

import hashlib
import hmac
import re

from common import redact

_DIGIT = "[0-9०-९]"
# Twelve digits, usually in groups of four. The first is never 0 or 1. The 16-digit virtual ID too.
AADHAAR = re.compile(
    rf"(?<![\w.])[2-9२-९]{_DIGIT}{{3}}(?:[\s-]?{_DIGIT}{{4}}){{2,3}}(?![\w]|\.{_DIGIT})"
)
LONG_NUMBER = re.compile(rf"(?<![\w.]){_DIGIT}(?:[\s-]?{_DIGIT}){{8,17}}(?!\w)")  # a bank account
HELPLINES = {"18001801551"}  # public numbers that our own answers contain

_SPOKEN = (
    "शून्य|जीरो|ज़ीरो|एक|दो|तीन|चार|पाँच|पांच|छह|छः|छे|सात|आठ|नौ|"
    "zero|shunya|ek|do|teen|char|chaar|paanch|panch|chhe|che|chah|saat|aath|nau|"
    "one|two|three|four|five|six|seven|eight|nine|डबल|ट्रिपल|double|triple"
)
SPOKEN_NUMBER = re.compile(
    rf"(?<!\S)(?:{_SPOKEN}|{_DIGIT}+)(?:[\s,-]+(?:{_SPOKEN}|{_DIGIT}+)){{5,}}(?=[\s,।.?!]|$)", re.I
)
_WORD = r"[^\W\d_][\w\u0900-\u0963'-]*"
_AFTER = r"(?=\s+(?:है|हूँ|हूं|हु|hai|hoon|hun|hu|h|bol|बोल)\b|\s+(?:है|हूँ|हूं))"
NAME = re.compile(
    rf"((?i:\bmera na+m|\bmera nam|\bmy name is|\bi am|\bthis is)\s+|(?:मेरा|हमारा)\s+नाम\s+)"
    rf"{_WORD}(?:\s+{_WORD}{_AFTER})?"
)
SPEAKING = re.compile(rf"((?i:\bmain|\bmai|\bme)\s+|मैं\s+){_WORD}(?:\s+{_WORD})?(?=\s+(?:बोल|bol))")


def _long(m: re.Match) -> str:
    return m[0] if re.sub(r"\D", "", m[0]) in HELPLINES else "[NUMBER]"


def mask(text: str) -> str:
    """The text with everything that looks like a person's details replaced."""
    text = NAME.sub(r"\1[NAME]", text)
    text = SPEAKING.sub(r"\1[NAME]", text)
    text = AADHAAR.sub("[AADHAAR]", text)
    text = redact(text)
    text = LONG_NUMBER.sub(_long, text)
    return SPOKEN_NUMBER.sub("[NUMBER]", text)


def mask_all(value):
    """The same for every string inside a dict or a list."""
    if isinstance(value, str):
        return mask(value)
    if isinstance(value, dict):
        return {key: mask_all(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [mask_all(item) for item in value]
    return value


def user_code(client: str, user: str, salt: str) -> str:
    """A code in the place of a Telegram number. Without the salt nobody can go back from it."""
    if not salt:
        raise ValueError("USER_SALT is empty")
    # Letters only, or the masks above could take a code for a phone number.
    digest = hmac.new(salt.encode(), f"{client}:{user}".encode(), hashlib.sha256).hexdigest()
    return "u_" + digest[:20].translate(str.maketrans("0123456789", "ghijklmnop"))
