"""The parts of the challenger that need no model: fusion, the prompt, citations and refusals."""

import numpy as np
import pytest

from src.rag import (
    REFUSAL,
    SYSTEM_PROMPT,
    Retriever,
    articles_of,
    build_messages,
    citations,
    is_hindi,
    is_refusal,
    rrf,
)

CHUNKS = [
    {"chunk_id": "17", "article": "17", "title": "Abolition of Untouchability", "part": "III",
     "part_title": "FUNDAMENTAL RIGHTS", "clauses": "", "notes": [],
     "text": "Untouchability is abolished and its practice in any form is forbidden."},
    {"chunk_id": "21A", "article": "21A", "title": "Right to education", "part": "III",
     "part_title": "FUNDAMENTAL RIGHTS", "clauses": "",
     "notes": ["Ins. by the Constitution (Eighty-sixth Amendment) Act, 2002."],
     "text": "The State shall provide free and compulsory education to all children."},
]  # fmt: skip


class FakeEmbedder:
    """Pretends that a question about school means Article 21A."""

    def encode(self, texts, kind):
        return np.array([[0.0, 1.0] if "school" in t else [1.0, 0.0] for t in texts])


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [2, 1, 3]])
    assert {fused[0][0], fused[1][0]} == {1, 2} and fused[2][0] == 3
    assert rrf([[5], [7]])[0][1] == pytest.approx(1 / 61)


def test_citations_are_read_in_both_languages():
    answer = "Untouchability is abolished [Art. 17]. Education is a right [Art. 21A] [Art. 17]."
    assert citations(answer) == ["17", "21A"]
    assert citations("छुआछूत समाप्त कर दी गई है [Art. 17]।") == ["17"]
    assert citations("यह [अनुच्छेद 243-I] में है") == ["243-I"]
    assert citations("The Preamble says so [Preamble].") == ["Preamble"]
    assert citations("No citation here.") == []


def test_refusals_are_recognised():
    assert is_refusal(REFUSAL["en"])
    assert is_refusal(f'"{REFUSAL["hi"]}"')
    assert not is_refusal("The President is elected by an electoral college [Art. 54].")


def test_the_prompt_holds_the_rules_and_the_articles():
    messages = build_messages("What does Article 17 say?", CHUNKS)
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert "ONLY" in SYSTEM_PROMPT and REFUSAL["hi"] in SYSTEM_PROMPT
    user = messages[1]["content"]
    assert "[Art. 17]" in user and "[Art. 21A]" in user
    assert "Eighty-sixth Amendment" in user  # the amendment notes go to the model too
    assert user.endswith("Question: What does Article 17 say?")


def test_language_is_told_by_the_script():
    assert is_hindi("राज्यपाल की नियुक्ति कौन करता है?")
    assert not is_hindi("Who appoints the Governor?")


def test_retriever_modes_without_a_real_model():
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]])
    retriever = Retriever(CHUNKS, embeddings, FakeEmbedder())
    assert articles_of(retriever.search("a school question", "dense", 2), CHUNKS) == ["21A", "17"]
    assert retriever.search("untouchability", "bm25", 1)[0][0] == 0
    assert articles_of(retriever.search("untouchability", "hybrid", 2), CHUNKS)[0] == "17"
    with pytest.raises(ValueError):
        retriever.search("anything", "hybrid+rerank")
