"""One fair spelling for Hindi text, before we count wrong words (WER) and characters (CER).

Whisper's own BasicTextNormalizer was not made for Devanagari. It replaces every Unicode "mark" with
a space, and the vowel signs (matras), the virama, the anusvara and the nukta are all marks:
"किताब" becomes "क त ब". We remove only what nobody can hear.

python -m src.normalize_hi "आज 1,000 किसान आए।"
"""

import re
import sys
import unicodedata

DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
INVISIBLE = re.compile("[\u200b-\u200f\u2060\ufeff\u00ad]")
# The dot under क ख ग ज फ marks sounds from Persian, Arabic and English, and is often left out:
# ज़मीन and जमीन are the same word. In ड़ and ढ़ it makes another letter, so there it stays.
OPTIONAL_NUKTA = re.compile("(?<![डढ])\u093c")
THOUSANDS = re.compile(r"(?<=\d),(?=\d)")  # 1,000 and 1,00,000
APOSTROPHES = re.compile("['\u2019\u02bc]")


def normalize_hi(text: str) -> str:
    """Return the text without punctuation, in lower case, with one spelling for each number."""
    # NFD writes "ज़" always as two characters, ज and the dot. NFC then joins Latin accents again;
    # it leaves क़ to फ़, ड़ and ढ़ in two parts.
    text = unicodedata.normalize("NFD", text)
    text = OPTIONAL_NUKTA.sub("", text)
    text = unicodedata.normalize("NFC", text).lower()
    text = INVISIBLE.sub("", text)
    text = THOUSANDS.sub("", text.translate(DIGITS))
    text = APOSTROPHES.sub("", text)  # don't -> dont, one word
    # Letters, marks (the matras!) and digits stay. Everything else, also । and ॥, is a space.
    text = "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text)
    return " ".join(text.split())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(normalize_hi(" ".join(sys.argv[1:])))
