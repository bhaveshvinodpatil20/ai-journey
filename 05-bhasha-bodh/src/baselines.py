"""Raj's track, three steps up: count words, give words a meaning, then read them in order."""

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from src.data import clean
from src.labels import KEYS

NAME = "bhasha-bodh-gru"
DIM = 100  # numbers in one word vector
PAD, UNKNOWN = 0, 1  # the first two entries of every vocabulary


# Step 1: TF-IDF and logistic regression


def tfidf_model(words: bool = True, chars: bool = True, C: float = 30.0) -> Pipeline:
    """`words` counts words and pairs of words, `chars` counts pieces of 2 to 5 characters."""
    parts = []
    if words:
        # The default pattern of scikit-learn cuts Hindi words at their vowel signs. This doesn't.
        parts.append(("words", TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2))))
    if chars:
        parts.append(("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2)))
    for _, part in parts:
        part.set_params(preprocessor=clean, sublinear_tf=True)
    return Pipeline(
        [
            ("features", FeatureUnion(parts)),
            ("model", LogisticRegression(alpha=1 / C, max_iter=1000)),
        ]
    )


# Step 2: word2vec


class Vocabulary:
    def __init__(self, words: Sequence[str]):
        self.words = list(words)
        self.index = {word: i for i, word in enumerate(self.words)}

    @classmethod
    def build(cls, texts: Sequence[str], at_least: int = 2) -> "Vocabulary":
        counts = Counter(word for text in texts for word in clean(text).split())
        return cls(["<pad>", "<unk>"] + [w for w, n in counts.most_common() if n >= at_least])

    def __len__(self) -> int:
        return len(self.words)

    def encode(self, text: str) -> list[int]:
        return [self.index.get(word, UNKNOWN) for word in clean(text).split()] or [UNKNOWN]


def train_word2vec(
    texts: Sequence[str],
    vocabulary: Vocabulary,
    window: int = 3,
    negatives: int = 10,
    epochs: int = 30,
    lr: float = 0.005,
    common: float = 1e-3,
    seed: int = 0,
    device: str = "cpu",
) -> np.ndarray:
    """Skip-gram with negative sampling. Returns one vector of length 1 for every word.

    The game: here is a word, which of these words stood next to it? One real neighbour, and ten
    random words. To win it, words that stand in similar places must get similar vectors.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    sentences = [np.array(vocabulary.encode(text)) for text in texts]
    counts = np.bincount(np.concatenate(sentences), minlength=len(vocabulary)).astype(float)
    # Very common words such as "को" say little about their neighbours, so we often skip them:
    # the more, the further its share of all words is above `common`.
    share = np.maximum(counts / counts.sum(), 1e-12)
    keep = np.minimum(1, np.sqrt(common / share))
    noise = torch.tensor(counts**0.75, device=device)

    inner = nn.Embedding(len(vocabulary), DIM, device=device)  # the vectors that we keep
    outer = nn.Embedding(len(vocabulary), DIM, device=device)
    nn.init.uniform_(inner.weight, -0.5 / DIM, 0.5 / DIM)
    nn.init.zeros_(outer.weight)
    optimizer = torch.optim.Adam([*inner.parameters(), *outer.parameters()], lr=lr)
    for _ in range(epochs):
        pairs = []
        for sentence in sentences:
            s = sentence[rng.random(len(sentence)) < keep[sentence]]
            for gap in range(1, window + 1):
                pairs += [(s[:-gap], s[gap:]), (s[gap:], s[:-gap])]
        middle, near = (np.concatenate(side) for side in zip(*pairs, strict=True))
        order = rng.permutation(len(middle))
        middle, near = (torch.tensor(side[order], device=device) for side in (middle, near))
        for m, n in zip(middle.split(2048), near.split(2048), strict=True):
            wrong = torch.multinomial(noise, len(m) * negatives, replacement=True)
            others = torch.cat([n[:, None], wrong.view(len(m), -1)], 1)
            match = (outer(others) @ inner(m)[:, :, None]).squeeze(-1)
            real = torch.zeros_like(match)
            real[:, 0] = 1
            loss = nn.functional.binary_cross_entropy_with_logits(match, real, reduction="none")
            optimizer.zero_grad()
            loss.sum(1).mean().backward()
            optimizer.step()
    vectors = nn.functional.normalize(inner.weight.detach(), dim=1).cpu().numpy()
    vectors[PAD] = 0
    return vectors


def neighbours(word: str, vocabulary: Vocabulary, vectors: np.ndarray, n: int = 6) -> list[str]:
    """The words whose vectors point in the most similar direction."""
    closeness = vectors @ vectors[vocabulary.index[clean(word)]]
    order = [i for i in np.argsort(-closeness) if i > UNKNOWN]
    return [vocabulary.words[i] for i in order[1 : n + 1]]


def average_vectors(
    texts: Sequence[str], vocabulary: Vocabulary, vectors: np.ndarray
) -> np.ndarray:
    """One vector for each sentence: the average of its words. The order is lost."""
    return np.stack([vectors[vocabulary.encode(text)].mean(0) for text in texts])


# Step 3: a GRU


class IntentGRU(nn.Module):
    """Reads the word vectors forwards and backwards, and keeps the strongest signal of each."""

    def __init__(self, vectors: np.ndarray, hidden: int = 128, dropout: float = 0.5):
        super().__init__()
        self.embed = nn.Embedding.from_pretrained(
            torch.tensor(vectors, dtype=torch.float32), freeze=False, padding_idx=PAD
        )
        self.gru = nn.GRU(vectors.shape[1], hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.answer = nn.Linear(2 * hidden, len(KEYS))

    def forward(self, words: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        x = self.dropout(self.embed(words))
        if lengths is None:  # one sentence without padding, as in the browser
            states, _ = self.gru(x)
        else:
            packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
            states, _ = pad_packed_sequence(
                self.gru(packed)[0], batch_first=True, padding_value=float("-inf")
            )
        return self.answer(self.dropout(states.max(1).values))


def make_batch(texts: Sequence[str], vocabulary: Vocabulary) -> tuple[torch.Tensor, torch.Tensor]:
    rows = [torch.tensor(vocabulary.encode(text)) for text in texts]
    return pad_sequence(rows, batch_first=True), torch.tensor([len(row) for row in rows])


def train_gru(
    model: IntentGRU,
    vocabulary: Vocabulary,
    train: tuple[Sequence[str], Sequence[int]],
    dev: tuple[Sequence[str], Sequence[int]],
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 2e-3,
    word_dropout: float = 0.1,
    seed: int = 0,
    device: str = "cuda",
) -> list[dict]:
    """fp16 on the GPU. Keeps the epoch with the best macro-F1 on the dev sentences."""
    from src.metrics import scores

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    texts, labels = np.array(train[0], dtype=object), np.array(train[1])
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * -(-len(texts) // batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=steps)
    half = device == "cuda"
    scaler = torch.amp.GradScaler(device, enabled=half)
    history, best = [], (-1.0, None)
    for epoch in range(1, epochs + 1):
        model.train()
        total, order = 0.0, rng.permutation(len(texts))
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            words, lengths = make_batch(texts[rows], vocabulary)
            # Hide a tenth of the words, so that it learns to live with words it doesn't know.
            hide = (torch.rand(words.shape) < word_dropout) & (words != PAD)
            words = words.masked_fill(hide, UNKNOWN).to(device)
            target = torch.tensor(labels[rows], device=device)
            with torch.autocast(device, torch.float16, enabled=half):
                loss = nn.functional.cross_entropy(
                    model(words, lengths), target, label_smoothing=0.1
                )
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.item() * len(rows)
        guess = predict_gru(model, vocabulary, dev[0], device).argmax(1)
        history.append({"epoch": epoch, "loss": total / len(texts), **scores(dev[1], guess)})
        if history[-1]["macro_f1"] > best[0]:
            kept = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best = (history[-1]["macro_f1"], kept)
    model.load_state_dict(best[1])
    model.eval()
    return history


@torch.inference_mode()
def predict_gru(
    model: IntentGRU, vocabulary: Vocabulary, texts: Sequence[str], device: str = "cpu"
) -> np.ndarray:
    """One row of 60 probabilities for each sentence."""
    model.to(device).eval()
    rows = []
    for start in range(0, len(texts), 256):
        words, lengths = make_batch(list(texts[start : start + 256]), vocabulary)
        rows.append(model(words.to(device), lengths).float().softmax(1).cpu().numpy())
    return np.concatenate(rows)


def save_gru(model: IntentGRU, vocabulary: Vocabulary, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    weights = {name: value.contiguous().cpu() for name, value in model.state_dict().items()}
    save_file(weights, folder / "model.safetensors")
    words = json.dumps(vocabulary.words, ensure_ascii=False)
    (folder / "vocab.json").write_text(words, encoding="utf-8", newline="\n")


def load_gru(weights: str | Path, words: str | Path) -> tuple[IntentGRU, Vocabulary]:
    vocabulary, state = (
        Vocabulary(json.loads(Path(words).read_text(encoding="utf-8"))),
        load_file(weights),
    )
    model = IntentGRU(np.zeros(state["embed.weight"].shape), state["answer.weight"].shape[1] // 2)
    model.load_state_dict(state)
    return model.eval(), vocabulary
