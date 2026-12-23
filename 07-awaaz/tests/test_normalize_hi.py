import pytest

from src.normalize_hi import normalize_hi


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("किताब", "किताब"),  # matras stay
        ("क्या हिंदी है?", "क्या हिंदी है"),  # so do the virama and the anusvara
        ("वह आया। वह गया॥", "वह आया वह गया"),
        ("ज़मीन और फ़सल", "जमीन और फसल"),  # an optional nukta goes
        ("सड़क पर पढ़ाई", "सड़क पर पढ़ाई"),  # ड़ and ढ़ are letters of their own
        ("१२ बजे", "12 बजे"),
        ("1,00,000 रुपये", "100000 रुपये"),
        ("नमस्ते,दुनिया", "नमस्ते दुनिया"),  # but a comma between words is a space
        ("  दो\n शब्द ", "दो शब्द"),
        ("क्\u200dया", "क्या"),
        ("COVID-19 का Test", "covid 19 का test"),
        ("don't", "dont"),
        ("।?!", ""),
    ],
)
def test_normalize_hi(text, expected):
    assert normalize_hi(text) == expected


def test_one_and_two_character_spellings_are_the_same():
    assert normalize_hi("\u095b\u092e\u0940\u0928") == normalize_hi("ज\u093cमीन")
    assert normalize_hi("स\u095cक") == normalize_hi("सड\u093cक")


def test_twice_is_the_same_as_once():
    text = "“ज़्यादा” से ज़्यादा १,००० लोग, Café में।"
    assert normalize_hi(normalize_hi(text)) == normalize_hi(text)
