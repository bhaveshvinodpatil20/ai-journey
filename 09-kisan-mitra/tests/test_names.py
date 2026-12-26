import pytest

from src.engine.intents import rows, schemes_in
from src.speech.names import repair


@pytest.mark.parametrize(
    ("heard", "repaired"),
    [
        ("केशीची के लिए कौन से कागज?", "केसीसी के लिए कौन से कागज?"),
        ("के सी सी, और फसल भीमा।", "केसीसी, और फसल बीमा।"),
        ("किसान क्रेडित कार्र क्या है", "किसान क्रेडिट कार्ड क्या है"),
        ("पीएम किशान सम्मान निधी", "पीएम किसान सम्मान निधि"),
        ("soil health card se kya fayda", "सॉइल हेल्थ कार्ड se kya fayda"),
        ("मुर्दा स्वास्थ कार्ड कहाँ मिलेगा", "मृदा स्वास्थ्य कार्ड कहाँ मिलेगा"),
    ],
)
def test_scheme_names_are_repaired(heard, repaired):
    assert repair(heard) == repaired


@pytest.mark.parametrize("text", ["कैसी है फसल", "किसी को पैसा मिला", "बीमार पत्ता", "", "कार्ड"])
def test_other_words_stay(text):
    assert repair(text) == text


def test_no_sentence_gains_or_loses_a_scheme():
    for row in rows():
        assert schemes_in(repair(row["text"])) == schemes_in(row["text"]), row["id"]


def test_a_dangerous_sentence_is_never_touched():
    text = "केशीची के पैसे से कौन सी दवा छिड़कूँ"
    assert repair(text) == text
