import io
import json
import time

import pytest

from common import get_logger, record_feedback, redact, timed


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("mail asha.k+farm@example.co.in now", "mail [EMAIL] now"),
        ("call 9876543210", "call [PHONE]"),
        ("call +91 98765 43210.", "call [PHONE]."),
        ("call 098765-43210", "call [PHONE]"),
        ("call 022-2345 6789", "call [PHONE]"),
        ("call +44 20 7946 0958", "call [PHONE]"),
        ("फ़ोन ९८७६५४३२१० है", "फ़ोन [PHONE] है"),
        ("Dr. Meera Joshi replied", "Dr. [NAME] replied"),
        ("My name is Asha Patil and I farm", "My name is [NAME] and I farm"),
        ("मेरा नाम आशा है", "मेरा नाम [NAME] है"),
        ("श्री रमेश आए", "श्री [NAME] आए"),
    ],
)
def test_redact_masks_personal_details(text, expected):
    assert redact(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "accuracy 0.9876543210 on 12345 rows",
        "Article 21A, year 1950",
        "took 1234567.8 ms",
        "2026-12-16 19:38:58,123 INFO started",
    ],
)
def test_redact_leaves_ordinary_numbers(text):
    assert redact(text) == text


def test_redact_masks_given_names():
    assert redact("ASHA met Ashan", names=["Asha"]) == "[NAME] met Ashan"


def test_logger_masks_arguments_and_tracebacks():
    log = get_logger("test-privacy")
    stream = io.StringIO()
    log.handlers[0].setStream(stream)
    log.info("caller %s", "9876543210")
    try:
        raise ValueError("bad contact asha@example.com")
    except ValueError:
        log.exception("failed")
    output = stream.getvalue()
    assert "[PHONE]" in output and "[EMAIL]" in output
    assert "9876543210" not in output and "asha@example.com" not in output


def test_get_logger_adds_one_handler():
    assert get_logger("test-once") is get_logger("test-once")
    assert len(get_logger("test-once").handlers) == 1


def test_timed_measures_the_block():
    with timed("sleep") as t:
        time.sleep(0.02)
    assert t.ms >= 15


def test_feedback_is_stored_masked(tmp_path, monkeypatch):
    path = tmp_path / "feedback.jsonl"
    monkeypatch.setenv("FEEDBACK_PATH", str(path))
    record_feedback("akshar", helpful=False, comment="wrong, call 9876543210")
    row = json.loads(path.read_text(encoding="utf-8"))
    assert row["project"] == "akshar"
    assert row["helpful"] is False
    assert row["comment"] == "wrong, call [PHONE]"
