"""Repair the names of the schemes after speech to text.

Our speech model hears "केशीची" for "केसीसी" and "कार्र" for "कार्ड", and then the router doesn't know
which scheme the farmer means. Two steps:

1. PROMPT goes to Whisper before it listens, so that it has seen the names.
2. `repair` compares every run of one to four words with the spellings below, by their sound, and
   puts the usual spelling in the place of a near match.

Only for speech: a farmer who types gets exactly what was typed. Developed on the sentences of
`data/intents.csv`; measured on the blind set and the voice notes only, never on the golden set.
"""

import re
import unicodedata

from src.engine.intents import danger

PROMPT = (
    "पीएम किसान सम्मान निधि, फसल बीमा योजना, किसान क्रेडिट कार्ड, केसीसी, मृदा स्वास्थ्य कार्ड, "
    "सॉइल हेल्थ कार्ड, ई-केवाईसी।"
)

# The usual spelling -> what it may look like: Devanagari, Latin letters, and mishearings.
NAMES = {
    "पीएम किसान": (
        "पीएम किसान",
        "पी एम किसान",
        "पीएम किशान",
        "पीयम किसान",
        "pm kisan",
        "pm kishan",
    ),
    "सम्मान निधि": ("सम्मान निधि", "समान निधि", "सम्मान निधी", "samman nidhi", "saman nidhi"),
    "फसल बीमा": ("फसल बीमा", "फसल भीमा", "फसल वीमा", "पसल बीमा", "fasal bima", "fasal beema"),
    "केसीसी": ("केसीसी", "के सी सी", "केशीची", "केसीची", "केशीशी", "के सी ची", "kcc", "k c c"),
    "क्रेडिट कार्ड": ("क्रेडिट कार्ड", "क्रेडिट कार्र", "करेडिट कार्ड", "क्रेडिट काड", "credit card"),
    "सॉइल हेल्थ कार्ड": ("सॉइल हेल्थ कार्ड", "सोइल हेल्थ कार्ड", "सोयल हेल्थ कार्ड", "soil health card"),
    "मृदा स्वास्थ्य कार्ड": ("मृदा स्वास्थ्य कार्ड", "मुर्दा स्वास्थ्य कार्ड", "mrida swasthya card"),
    "ई-केवाईसी": ("ई केवाईसी", "ईकेवाईसी", "ई के वाई सी", "ekyc", "e kyc"),
}
MAX_WORDS = 4
CLOSE = 0.85  # how alike two sounds must be, from 0 to 1
SHORTEST = 4  # shorter sounds are too easy to confuse, so they have to match exactly

# Sounds that our speech model mixes up: श/ष/स/च, long and short vowels, aspirated and plain.
_SAME = str.maketrans(
    {
        "श": "स", "ष": "स", "च": "स", "छ": "स", "ख": "क", "घ": "ग", "झ": "ज", "ठ": "ट", "ढ": "ड",
        "थ": "त", "ध": "द", "फ": "प", "भ": "ब", "व": "ब", "ण": "न", "ई": "इ", "ऊ": "उ", "ऐ": "ए",
        "औ": "ओ", "ी": "ि", "ू": "ु", "ै": "े", "ौ": "ो", "ॉ": "ो", "ऑ": "ओ",
    }
)  # fmt: skip


def sound(text: str) -> str:
    """A rough spelling by ear: "केशीची" and "केसीसी" become the same."""
    text = unicodedata.normalize("NFD", text.lower())
    text = re.sub("[\u093c\u094d\u0901\u0902\u200b-\u200d]", "", text)  # nukta, virama, nasals
    text = re.sub(r"[^a-z0-9\u0900-\u097f]", "", text).translate(_SAME)
    return re.sub(r"([\u0900-\u097f])\1+", r"\1", text)


def alike(a: str, b: str) -> float:
    """1 minus the edit distance, as a share of the longer one."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        before, row[0] = row[0], i
        for j, y in enumerate(b, start=1):
            before, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, before + (x != y))
    return 1 - row[-1] / max(len(a), len(b), 1)


_SOUNDS = {sound(v): name for name, variants in NAMES.items() for v in variants}


def match(words: list[str]) -> tuple[float, str]:
    """How much these words sound like a scheme name (0 if too little), and which one."""
    heard = sound("".join(words))
    if heard in _SOUNDS:
        return 1.0, _SOUNDS[heard]
    if len(heard) < SHORTEST:
        return 0.0, ""
    best = max(_SOUNDS, key=lambda known: alike(heard, known))
    score = alike(heard, best)
    if len(best) < SHORTEST + 2 or heard[0] != best[0] or score < CLOSE:
        return 0.0, ""
    return score, _SOUNDS[best]


def repair(text: str) -> str:
    """The same sentence with the usual spelling of every scheme name in it."""
    if danger(text):  # never touch a sentence that the safety rule has to see
        return text
    words, out, i = text.split(), [], 0
    while i < len(words):
        found = (0.0, "", 1)  # how alike, the name, how many words
        for size in range(1, min(MAX_WORDS, len(words) - i) + 1):
            # The best match wins, not the longest: "soil health card se" is one word too many.
            score, name = match(words[i : i + size])
            if score > found[0]:
                found = (score, name, size)
            if re.search(r"[,।.?!]$", words[i + size - 1]):
                break  # a name doesn't go on after a comma or a full stop
        score, name, size = found
        if score:
            out.append(name + re.search(r"[,।.?!]*$", words[i + size - 1])[0])
        else:
            out.append(words[i])
        i += size
    return " ".join(out)
