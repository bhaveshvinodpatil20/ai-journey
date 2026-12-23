import numpy as np
import pytest

from src.asr import TINY, error_rates, interval, load, script_of, transcribe


def test_error_rates_count_words_and_characters():
    rates = error_rates(["मेरा नाम राज है।"], ["मेरा नाम राजू है"])
    assert rates["wer"] == pytest.approx(1 / 4)
    assert rates["cer"] == pytest.approx(1 / 15)


def test_punctuation_and_nukta_are_no_mistakes():
    assert error_rates(["ज़मीन, १०० एकड़।"], ["जमीन 100 एकड़"]) == {"wer": 0, "cer": 0}


def test_invented_words_push_wer_above_one():
    assert error_rates(["नमस्ते"], ["नमस्ते नमस्ते नमस्ते"])["wer"] == 2


def test_interval_surrounds_the_score():
    references = ["एक दो तीन चार"] * 20
    predictions = ["एक दो तीन चार"] * 10 + ["एक दो"] * 10
    low, high = interval(references, predictions)
    assert low < error_rates(references, predictions)["wer"] < high


def test_script_of():
    assert script_of("मौसम का app") == "Devanagari"
    assert script_of("mausam kaisa hai") == "Latin"
    assert script_of("موسم کیسا ہے") == "Arabic"
    assert script_of("123 ?") == "Nothing"


@pytest.mark.heavy
def test_whisper_tiny_answers():
    processor, model = load(TINY)
    assert isinstance(transcribe(processor, model, [np.zeros(16_000, np.float32)])[0], str)
