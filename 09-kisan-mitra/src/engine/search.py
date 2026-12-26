"""Find the sections that answer a question: the search of 06 Samvidhan Saathi, for the schemes.

The same parts: e5 embeddings, BM25 on words, both rankings merged, then a reranker. Two things are
new. BM25 can read Devanagari, because our section titles are in Hindi too. And when a question
names a scheme, only the sections of that scheme are searched.
"""

import math
import re
from collections import Counter, defaultdict

import numpy as np

from src.engine.intents import clean, schemes_in
from src.engine.schemes import passage

EMBEDDER = ("intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3")  # MIT
RERANKER = (  # Apache-2.0
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    "1427fd652930e4ba29e8149678df786c240d8825",
)
MODES = ("bm25", "dense", "hybrid", "hybrid+rerank")

# Words that stand in nearly every question.
STOPWORDS = set(
    """a an the of to in on at by for from with as is are be it this that or and any shall will
    may under such their his her he she का की के को में से है हैं पर और या क्या कैसे कितना कितनी कितने कौन कब
    कहाँ मुझे मेरा मेरी मेरे करें करना हो ka ki ke ko me mein se hai hain par aur ya kya kaise kitna kitni
    kitne kaun kab kahan mujhe mera meri mere kare karna ho""".split()
)


def tokenize(text: str) -> list[str]:
    return [word for word in clean(text).split() if word not in STOPWORDS]


class BM25:
    """Okapi BM25, as in 06."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b, self.n = k1, b, len(documents)
        self.index: dict[str, dict[int, int]] = defaultdict(dict)
        self.lengths = []
        for i, text in enumerate(documents):
            tokens = tokenize(text)
            self.lengths.append(len(tokens))
            for word, count in Counter(tokens).items():
                self.index[word][i] = count
        self.average = sum(self.lengths) / max(1, self.n)

    def scores(self, question: str) -> np.ndarray:
        total = np.zeros(self.n)
        for word in tokenize(question):
            found = self.index.get(word, {})
            idf = math.log(1 + (self.n - len(found) + 0.5) / (len(found) + 0.5))
            for i, tf in found.items():
                norm = 1 - self.b + self.b * self.lengths[i] / self.average
                total[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return total


class Embedder:
    """multilingual-e5-small. It wants "query: " before questions and "passage: " before texts."""

    def __init__(self, device: str = "cpu"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch, self.device = torch, device
        self.tokenizer = AutoTokenizer.from_pretrained(EMBEDDER[0], revision=EMBEDDER[1])
        model = AutoModel.from_pretrained(EMBEDDER[0], revision=EMBEDDER[1], dtype=torch.float32)
        self.model = model.to(device).eval()

    def encode(self, texts: list[str], kind: str, batch_size: int = 32) -> np.ndarray:
        assert kind in ("query", "passage")
        out = []
        for i in range(0, len(texts), batch_size):
            batch = [f"{kind}: {text}" for text in texts[i : i + batch_size]]
            tokens = self.tokenizer(
                batch, padding=True, truncation=True, max_length=512, return_tensors="pt"
            ).to(self.device)
            with self.torch.inference_mode():
                hidden = self.model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            mean = (hidden * mask).sum(1) / mask.sum(1)
            out.append(self.torch.nn.functional.normalize(mean, dim=-1).float().cpu().numpy())
        return np.concatenate(out)


class Reranker:
    """Reads the question and one section together, and gives one score."""

    def __init__(self, device: str = "cpu"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch, self.device = torch, device
        self.tokenizer = AutoTokenizer.from_pretrained(RERANKER[0], revision=RERANKER[1])
        model = AutoModelForSequenceClassification.from_pretrained(
            RERANKER[0], revision=RERANKER[1], dtype=torch.float32
        )
        self.model = model.to(device).eval()

    def score(self, question: str, passages: list[str]) -> np.ndarray:
        tokens = self.tokenizer(
            [question] * len(passages), passages, padding=True, truncation="only_second",
            max_length=256, return_tensors="pt",
        ).to(self.device)  # fmt: skip
        with self.torch.inference_mode():
            return self.model(**tokens).logits[:, 0].float().cpu().numpy()


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion: each ranking gives 1 / (k + place) to everything on it."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for place, i in enumerate(ranking, start=1):
            scores[i] += 1 / (k + place)
    return sorted(scores, key=lambda i: -scores[i])


class Search:
    """`vectors`: the embedded passages, if they were made before. On ZeroGPU nothing can be
    computed while the app starts, so the Space brings them along (app/deploy.py)."""

    def __init__(
        self, chunks: list[dict], embedder, reranker=None, mode: str = "hybrid", vectors=None
    ):
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}, expected one of {MODES}")
        self.chunks, self.embedder, self.reranker, self.mode = chunks, embedder, reranker, mode
        self.passages = [passage(chunk) for chunk in chunks]
        self.bm25 = BM25(self.passages)
        if vectors is None and embedder:
            vectors = embedder.encode(self.passages, "passage")
        if vectors is not None and len(vectors) != len(chunks):
            raise ValueError(f"{len(vectors)} vectors for {len(chunks)} sections")
        self.vectors = vectors

    def find(self, question: str, k: int = 5, mode: str | None = None) -> list[dict]:
        """The k best sections, best first."""
        mode = mode or self.mode
        named = schemes_in(question)
        allowed = [i for i, c in enumerate(self.chunks) if not named or c["scheme"] in named]
        words = self.bm25.scores(question)
        by_words = [i for i in sorted(allowed, key=lambda i: -words[i]) if words[i] > 0][:15]
        if mode == "bm25":
            return [self.chunks[i] for i in by_words[:k]]
        near = self.vectors @ self.embedder.encode([question], "query")[0]
        by_meaning = sorted(allowed, key=lambda i: -near[i])[:15]
        if mode == "dense":
            return [self.chunks[i] for i in by_meaning[:k]]
        best = rrf([by_meaning, by_words])
        if mode == "hybrid+rerank":
            best = best[:12]
            scores = self.reranker.score(question, [self.passages[i] for i in best])
            best = [best[i] for i in np.argsort(-scores)]
        return [self.chunks[i] for i in best[:k]]


def has_devanagari(text: str) -> bool:
    return bool(re.search(r"[\u0900-\u097f]", text))
