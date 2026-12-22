"""BM25 keyword search that answers by quoting the best-matching Article. No language model.

An inverted index is the list at the back of a book: for every word, the pages it is on. BM25 then
scores each Article for a question: a rare word that the Article repeats counts for a lot, a common
word like "State" for little, and a long Article gets no bonus just for being long.
"""

import math
import re
from collections import Counter, defaultdict

# Words too common to tell Articles apart. A short list of our own, so that "not" and "no" stay in:
# they matter in law.
STOPWORDS = set(
    """a an the of to in on at by for from with as is are was were be been being it its this that
    these those which who whom what when where how why do does did can could shall should may might
    will would i me my we our you your he she they them their his her or and if any such so than
    there here about into under over upon whether also only other""".split()
)


def stem(word: str) -> str:
    """A very small stemmer: "rights" and "right", "elected" and "election" end up close."""
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ied", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)] + ("y" if suffix in ("ies", "ied") else "")
            break
    return word


def tokenize(text: str) -> list[str]:
    """Lower-case words and numbers, without stopwords, stemmed. "21A" stays one token."""
    words = re.findall(r"[a-z]+|\d+[a-z]*", text.lower())
    return [stem(w) for w in words if w not in STOPWORDS]


class BM25:
    """Okapi BM25 over a list of documents, with an inverted index.

    k1 says how fast repeating a word stops helping; b how much a long document is held back.
    1.5 and 0.75 are the usual values.
    """

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.lengths = []
        self.index: dict[str, dict[int, int]] = defaultdict(dict)  # word -> {document: count}
        for doc_id, text in enumerate(documents):
            tokens = tokenize(text)
            self.lengths.append(len(tokens))
            for word, count in Counter(tokens).items():
                self.index[word][doc_id] = count
        self.n = len(documents)
        self.average_length = sum(self.lengths) / max(1, self.n)

    def idf(self, word: str) -> float:
        """How rare a word is. In every document: close to 0. In one document: about 6 here."""
        df = len(self.index.get(word, {}))
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def term_score(self, word: str, doc_id: int) -> float:
        tf = self.index.get(word, {}).get(doc_id, 0)
        if not tf:
            return 0.0
        norm = 1 - self.b + self.b * self.lengths[doc_id] / self.average_length
        return self.idf(word) * tf * (self.k1 + 1) / (tf + self.k1 * norm)

    def scores(self, query: str) -> dict[int, float]:
        """The score of every document that shares at least one word with the query."""
        totals: dict[int, float] = defaultdict(float)
        for word in tokenize(query):
            for doc_id in self.index.get(word, {}):
                totals[doc_id] += self.term_score(word, doc_id)
        return dict(totals)

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        ranked = sorted(self.scores(query).items(), key=lambda item: -item[1])
        return ranked[:k]


def rank_articles(hits: list[tuple[int, float]], chunks: list[dict]) -> list[str]:
    """Turn ranked chunks into ranked Articles: the first chunk of an Article decides its place."""
    seen: list[str] = []
    for doc_id, _ in hits:
        article = chunks[doc_id]["article"]
        if article not in seen:
            seen.append(article)
    return seen


# Below this score the best Article shares only common words with the question, so we say so instead
# of quoting it. Chosen on our own made-up questions in 01_bm25.ipynb, not on the evaluation set.
MIN_SCORE = 7.0


def quote(question: str, index: BM25, chunks: list[dict], min_score: float = MIN_SCORE) -> dict:
    """Answer by quoting the best chunk, or say that nothing matches well enough."""
    hits = index.search(question, k=5)
    if not hits or hits[0][1] < min_score:
        return {"answer": None, "articles": [], "chunks": [], "score": hits[0][1] if hits else 0.0}
    best = chunks[hits[0][0]]
    return {
        "answer": best["text"],
        "articles": [best["article"]],
        "chunks": [best],
        "score": hits[0][1],
    }
