import io
import json
from datetime import UTC, date, datetime, timedelta

import pytest

from src.logs import KEEP_DAYS, LogStore
from src.privacy import mask, user_code


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("मेरा नंबर 9876543210 है", "मेरा नंबर [PHONE] है"),
        ("call +91 98765 43210", "call [PHONE]"),
        ("आधार 2345 6789 0123 है", "आधार [AADHAAR] है"),
        ("aadhaar 987654321098", "aadhaar [AADHAAR]"),
        ("आधार २३४५ ६७८९ ०१२३", "आधार [AADHAAR]"),
        ("खाता 30123456789 में", "खाता [NUMBER] में"),
        ("मेरा नाम रमेश है", "मेरा नाम [NAME] है"),
        ("मेरा नाम रमेश पाटिल है", "मेरा नाम [NAME] है"),
        ("mera naam ramesh patil hai", "mera naam [NAME] hai"),
        ("मैं सुरेश बोल रहा हूँ", "मैं [NAME] बोल रहा हूँ"),
        ("नौ आठ सात छह पाँच चार तीन दो एक शून्य पर", "[NUMBER] पर"),
        ("mail a.b@example.com", "mail [EMAIL]"),
    ],
)
def test_personal_details_are_masked(text, masked):
    assert mask(text) == masked


@pytest.mark.parametrize(
    "text",
    [
        "पीएम किसान में साल में 6000 रुपये, 2000 की तीन किस्तें",
        "किसान कॉल सेंटर 1800-180-1551",
        "खरीफ 15 जुलाई 2026 तक, 1.5 प्रतिशत",
        "एक या दो हेक्टेयर ज़मीन",
        "मैं किसान हूँ",
        "2026-12-26T10:00:00.123+00:00",
    ],
)
def test_ordinary_sentences_stay(text):
    assert mask(text) == text


def test_the_user_code_hides_the_number_and_survives_the_mask():
    code = user_code("bot", "9876543210", "salt")
    assert "9876543210" not in code and mask(code) == code
    assert code == user_code("bot", "9876543210", "salt")
    assert (
        len({code, user_code("bot", "9876543210", "other"), user_code("x", "9876543210", "salt")})
        == 3
    )
    with pytest.raises(ValueError):
        user_code("bot", "1", "")


@pytest.fixture
def store(tmp_path):
    return LogStore(tmp_path, console=io.StringIO())


def test_what_is_written_is_masked_at_every_depth(store):
    store.write("ask", user="u_a", question="मेरा नंबर 9876543210", more={"x": ["2345 6789 0123"]})
    text = next(store.folder.iterdir()).read_text("utf-8")
    assert "9876543210" not in text and "6789" not in text
    assert "[PHONE]" in text and "[AADHAAR]" in text


def test_the_console_never_shows_the_user_or_the_question(store):
    store.write("ask", user="u_a", question="राज़ की बात", status=200)
    shown = store.console.getvalue()
    assert "u_a" not in shown and "राज़" not in shown and '"status": 200' in shown


def test_logs_are_kept_for_14_days(store):
    today = date(2026, 12, 26)
    for age in (0, 1, KEEP_DAYS, KEEP_DAYS + 1, 40):
        (store.folder / f"{today - timedelta(days=age)}.jsonl").write_text("{}\n")
    (store.folder / "notes.txt").write_text("not a log")
    assert store.purge(today) == 2
    left = [p.stem for p in store.files()]
    assert left == [str(today - timedelta(days=age)) for age in (KEEP_DAYS, 1, 0)]
    assert (store.folder / "notes.txt").exists()


def test_delete_takes_out_one_user_from_every_day(store):
    store.write("ask", user="u_a")
    store.write("ask", user="u_b")
    old = store.folder / f"{datetime.now(UTC).date() - timedelta(days=3)}.jsonl"
    old.write_text(json.dumps({"user": "u_a"}) + "\n" + json.dumps({"user": "u_c"}) + "\n")
    assert store.delete_user("u_a") == 2
    assert sorted(row["user"] for row in store.rows()) == ["u_b", "u_c"]
    assert "u_a" not in "".join(p.read_text("utf-8") for p in store.folder.iterdir())
    assert store.delete_user("u_a") == 0
