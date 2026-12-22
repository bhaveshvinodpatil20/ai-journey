"""BM25 on a few made-up documents: no data or model needed."""

from src.bm25 import BM25, quote, rank_articles, stem, tokenize

DOCS = [
    "Untouchability is abolished and its practice in any form is forbidden.",
    "The State shall not deny to any person equality before the law.",
    "The State shall provide free and compulsory education to all children.",
    "The State shall endeavour to secure for the citizens a uniform civil code. " * 4,
]
CHUNKS = [{"article": a, "text": t} for a, t in zip(["17", "14", "21A", "44"], DOCS, strict=True)]


def test_tokenize_keeps_what_matters_in_law():
    assert {"no", "not"} <= set(tokenize("No person shall NOT be deprived"))
    assert "the" not in tokenize("the State")
    assert "21a" in tokenize("Article 21A")
    assert tokenize("राज्यपाल कौन है?") == []  # Devanagari has no Latin letters to keep


def test_stem_brings_word_forms_together():
    assert stem("rights") == stem("right")
    assert stem("duties") == "duty"
    assert stem("is") == "is"  # too short to cut


def test_rare_words_count_more_than_common_ones():
    index = BM25(DOCS)
    assert index.idf("untouchability") > index.idf("state")
    assert index.search("untouchability")[0][0] == 0


def test_long_documents_get_no_bonus_for_length():
    index = BM25(DOCS)
    # "secure" is once in the short document and four times in the long one, which is four times as
    # long. Repeating helps, but far less than four times.
    short = BM25(["secure the vote", "secure " * 4 + "the vote " * 4])
    assert short.term_score("secure", 1) < 2 * short.term_score("secure", 0)
    assert index.scores("education")  # only documents with the word get a score
    assert set(index.scores("education")) == {2}


def test_quote_returns_the_text_or_nothing():
    index = BM25(DOCS)
    found = quote("Is untouchability abolished?", index, CHUNKS, min_score=0.5)
    assert found["articles"] == ["17"] and found["answer"] == DOCS[0]
    nothing = quote("Who won the cricket match?", index, CHUNKS, min_score=0.5)
    assert nothing["answer"] is None and nothing["articles"] == []


def test_rank_articles_keeps_the_best_chunk_of_each_article():
    chunks = [{"article": "19"}, {"article": "19"}, {"article": "21"}]
    assert rank_articles([(1, 9.0), (2, 5.0), (0, 1.0)], chunks) == ["19", "21"]
