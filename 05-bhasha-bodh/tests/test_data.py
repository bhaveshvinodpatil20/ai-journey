import re

from src.data import clean, load_hinglish, parse_slots
from src.labels import INTENTS, KEYS


def test_clean_gives_one_spelling():
    assert clean("कल  सुबह ६ बजे, अलार्म लगा दो!") == "कल सुबह 6 बजे अलार्म लगा दो"
    assert clean("Alexa, गाना बजाओ।") == "alexa गाना बजाओ"
    assert clean("आवा\u095b") == clean("आवा\u091c\u093c")  # both ways to write ज़
    assert clean("बत्ती\u200d") == "बत्ती"
    assert clean("हूँ मँगवा दुःख") == "हूँ मँगवा दुःख"  # vowel signs and nasal marks stay
    assert clean(" ?! ") == ""


def test_slots_become_one_tag_for_each_word():
    words, tags = parse_slots("[date : शुक्रवार] को सुबह [time : नौ बजे] मुझे जगा दो")
    assert words == "शुक्रवार को सुबह नौ बजे मुझे जगा दो".split()
    assert tags == ["B-date", "O", "O", "B-time", "I-time", "O", "O", "O"]
    assert parse_slots("चुप रहो") == (["चुप", "रहो"], ["O", "O"])


def test_every_intent_has_two_names():
    assert len(KEYS) == 60
    for english, hindi in INTENTS.values():
        assert re.fullmatch(r"[A-Za-z' ]+", english)
        assert re.fullmatch(r"[\u0900-\u097f -]+", hindi)


def test_hinglish_set_is_complete():
    rows = load_hinglish()
    assert len(rows) == 120
    assert (rows.intent.value_counts() == 2).all() and set(rows.intent) == set(KEYS)
    assert not rows.hinglish.duplicated().any() and not rows.devanagari.duplicated().any()
    for latin, hindi in zip(rows.hinglish, rows.devanagari, strict=True):
        assert re.fullmatch(r"[a-z0-9 ]+", latin)
        assert not re.search(r"[a-zA-Z]", hindi)
        assert re.findall(r"\d+", latin) == re.findall(r"\d+", hindi)
