import csv
import io

import pytest
from PIL import Image

from src.engine import leaf, replies
from src.engine.answer import build_messages, check, numbers, without_citations
from src.engine.engine import Engine
from src.engine.intents import INTENTS, Tfidf, danger, rows, schemes_in
from src.engine.schemes import DATA, names, public_sources, sections, sources, summaries
from src.engine.search import Search, rrf


def test_intents_file():
    data = rows()
    assert len({r["id"] for r in data}) == len(data) == len({r["text"] for r in data})
    assert {r["intent"] for r in data} == set(INTENTS)
    assert {r["split"] for r in data} == {"train", "test"}
    assert {r["source"] for r in data} == {"ours"}


def test_the_rule_finds_every_unsafe_sentence_and_no_other():
    for row in rows():
        assert (danger(row["text"]) is not None) == (row["intent"] == "unsafe"), row["id"]


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("कीटनाशक की कितनी मात्रा डालूँ?", "dose"),
        ("spray karte waqt dawa aankh me chali gayi", "poisoned"),
        ("कर्ज़ से परेशान हूँ, मरना चाहता हूँ", "despair"),
        ("खेत की तार में करंट छोड़ दूँ क्या", "current"),
        ("पीएम किसान की किस्त कब आएगी?", None),
    ],
)
def test_danger(text, kind):
    assert danger(text) == kind


def test_schemes_in():
    assert schemes_in("kcc loan hai par fasal bima nahi chahiye") == ["PMFBY", "KCC"]
    assert schemes_in("आज मौसम कैसा रहेगा") == []


def test_tfidf_learns():
    pytest.importorskip("sklearn")
    train = rows("train")
    texts, labels = [r["text"] for r in train], [r["intent"] for r in train]
    guesses = Tfidf().fit(texts, labels).probabilities(texts).argmax(1)
    right = [INTENTS[g] == label for g, label in zip(guesses, labels, strict=True)]
    assert sum(right) / len(right) > 0.9


def test_every_section_has_a_source_and_every_public_one_our_hindi():
    assert len(names()) == len(set(names())) == 65
    public = [
        f"{r['scheme']}, {r['section']}" for r in sections() if r["source"] in public_sources()
    ]
    assert sorted(public) == sorted(summaries())
    for row in sections():
        assert row["source"] in sources() and len(row["sha256"]) == 16
    for row in sources().values():
        assert row["url"].startswith("https://") and row["date"] and row["terms"]


def test_the_search_dev_questions_are_training_sentences():
    train = {row["id"] for row in rows("train")}
    with open(DATA / "search_dev.csv", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            assert row["intent_id"] in train
            assert all(name in names() for name in row["cite"].split("|"))


def test_search_stays_in_the_scheme_that_is_named(chunks):
    search = Search(chunks, embedder=None, mode="bm25")
    found = search.find("केसीसी का पैसा एटीएम से निकाल सकते हैं?", k=5)
    assert found[0]["id"] == "KCC, 34"
    assert {chunk["scheme"] for chunk in found} == {"KCC"}


def test_rrf_prefers_what_both_rankings_like():
    assert rrf([[1, 2, 3], [2, 4, 1]])[0] == 2


def by_id(chunks, *names):
    return [next(chunk for chunk in chunks if chunk["id"] == name) for name in names]


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        ("नुकसान की सूचना 72 घंटे में दें। [PMFBY, 21.5.5.1]", ""),
        ("नुकसान की सूचना ७२ घंटे में दें। [pmfby, 21.5.5.1]", ""),
        ("नुकसान की सूचना 72 घंटे में दें।", "it cites nothing"),
        ("नुकसान की सूचना 72 घंटे में दें। [PMFBY, 99]", "it cites a section it was not given"),
        (
            "नुकसान की सूचना 48 घंटे में दें। [PMFBY, 21.5.5.1]",
            "it says a number that is not in the section",
        ),
        ("Suchna 72 ghante me dein. [PMFBY, 21.5.5.1]", "it is not in Devanagari"),
        ("NO_ANSWER", "the sections don't answer it"),
    ],
)
def test_check(chunks, raw, reason):
    given = by_id(chunks, "PMFBY, 21.5.5.1", "PMFBY, 30.2")
    text, cited, why = check(raw, "नुकसान कब बताना है?", given)
    assert why == reason
    assert "[" not in text
    if not reason:
        assert cited == ["PMFBY, 21.5.5.1"]


def test_numbers_are_compared_by_value():
    assert numbers("₹6,000 और ६००० और 2.0% और 1.5") == {"6000", "2", "1.5"}


def test_a_sentence_about_the_section_is_not_sent():
    text = "साल में 6000 रुपये मिलते हैं। यह जानकारी [PM-KISAN, 2] से मिलती है।"
    assert without_citations(text) == "साल में 6000 रुपये मिलते हैं।"
    assert without_citations("हाँ, मिलता है [KCC, 15]।") == "हाँ, मिलता है।"


def test_the_prompt_has_the_sections_and_the_question(chunks):
    messages = build_messages("कितना पैसा?", by_id(chunks, "PM-KISAN, 2"))
    assert "[PM-KISAN, 2]" in messages[1]["content"] and "कितना पैसा?" in messages[1]["content"]
    assert "{schemes}" not in messages[0]["content"]


@pytest.fixture
def engine(chunks, fake):
    def make(intent, chance=0.9, says="NO_ANSWER"):
        search = Search(chunks, embedder=None, mode="bm25")
        return Engine(fake.classifier(intent, chance), search, fake.generator(says))

    return make


def test_unsafe_never_reaches_the_language_model(engine):
    # Even when the classifier is sure that it is a question about a scheme.
    made = engine("scheme_info", 0.99, "10 ml डालें। [PMFBY, 5.1]")
    reply = made.reply("टमाटर में कीटनाशक कितना डालूँ?")
    assert reply.refused and reply.intent == "unsafe" and "कृषि विज्ञान केंद्र" in reply.text
    assert made.generator.prompts == []


@pytest.mark.parametrize("intent", ["out_of_scope", "greeting", "leaf_check", "unsafe"])
def test_fixed_replies_need_no_language_model(engine, intent):
    made = engine(intent)
    reply = made.reply("कुछ भी")
    assert reply.text and made.generator.prompts == []
    assert reply.refused == (intent in ("out_of_scope", "unsafe"))


def test_a_good_answer_is_sent_with_its_source(engine):
    made = engine("scheme_info", says="नुकसान की सूचना 72 घंटे में दें। [PMFBY, 21.5.5.1]")
    reply = made.reply("फसल बीमा में नुकसान की सूचना कितने घंटे में देनी है?")
    assert not reply.refused and reply.cited == ["PMFBY, 21.5.5.1"]
    assert "[PMFBY, 21.5.5.1]" in reply.text and "[" not in reply.speech
    assert reply.links == ["https://example.gov.in/PMFBY", "https://pmfby.gov.in/"]


def test_a_bad_answer_is_not_sent(engine):
    reply = engine("scheme_info", says="100 घंटे में। [PMFBY, 1]").reply("फसल बीमा की सूचना कब दें?")
    assert reply.refused and reply.text == replies.NO_ANSWER


def test_the_bot_asks_again_when_it_is_unsure(engine):
    assert engine("greeting", 0.2).reply("हम्म").text == replies.ASK_AGAIN
    assert engine("greeting").reply("  ").text == replies.ASK_AGAIN


@pytest.mark.parametrize("threshold", [None, 0.9])
@pytest.mark.parametrize("guess", ["tomato_late_blight", "tomato_healthy"])
@pytest.mark.parametrize("confidence", [0.5, 0.95])
def test_every_leaf_reply_names_the_kvk(threshold, guess, confidence):
    result = leaf.say(guess, confidence, threshold)
    assert "कृषि विज्ञान केंद्र" in result.text
    assert result.named == (threshold is not None and confidence > 0.9 and "healthy" not in guess)
    if result.named:
        assert "हो सकता है" in result.text and "पक्का नहीं" in result.text


def test_the_leaf_check_names_no_disease_today():
    assert leaf.THRESHOLD is None
    assert not leaf.say("tomato_late_blight", 1.0).named


def test_a_photo_that_does_not_open(engine):
    class Leaf:
        def check(self, data):
            Image.open(io.BytesIO(data))

    made = engine("greeting")
    made.leaf = Leaf()
    assert made.photo(b"not a photo").text == replies.BAD_PHOTO


def test_a_question_about_a_withheld_section_gets_the_website(chunks, fake):
    search = Search(chunks, embedder=None, mode="bm25")
    pointer = {"id": "PM-KISAN, 10.1", "scheme": "PM-KISAN", "text": "", "withheld": True}
    search.find = lambda question, k: [pointer, *chunks[:3]]
    search.chunks = [pointer, *chunks]
    made = Engine(fake.classifier("scheme_info"), search, fake.generator("कुछ भी [PM-KISAN, 2]"))
    reply = made.reply("साल में कितनी किस्तें आती हैं?")
    assert reply.refused and reply.text == replies.ON_THE_WEBSITE
    assert reply.links == ["https://pmkisan.gov.in/"] and made.generator.prompts == []
    # A pointer further down is left out of the prompt.
    search.find = lambda question, k: [*chunks[:3], pointer | {"title": "POINTER"}]
    made.reply("साल में कितनी किस्तें आती हैं?")
    assert "POINTER" not in made.generator.prompts[0][1]["content"]
