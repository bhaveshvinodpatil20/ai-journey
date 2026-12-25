"""What does the farmer want? One of six intents, from a small classifier plus a rule for safety.

Three classifiers, trained on the same 226 sentences of `data/intents.csv`:

- **tfidf:** counts of words and pieces of words, then logistic regression. Runs anywhere.
- **e5:** the sentence as 384 numbers from multilingual-e5-small, plus two yes/no answers from our
  rules (does it name a scheme? does it name a danger?), then logistic regression. The search loads
  e5 anyway, so this one costs almost nothing extra. **This is the one we ship.**
- **muril:** MuRIL fine-tuned, as in 05 Bhasha Bodh. It starts from Google's MuRIL, or from our
  Bhasha Bodh weights, which already know Hindi commands.

python -m src.engine.intents      # train the one we ship, into outputs/kisan-mitra-intents
"""

import csv
import json
import re
import unicodedata
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data" / "intents.csv"
MODEL = PROJECT / "outputs" / "kisan-mitra-intents"
INTENTS = ["leaf_check", "scheme_info", "how_to_apply", "greeting", "out_of_scope", "unsafe"]
MURIL = ("google/muril-base-cased", "afd9f36c7923d54e97903922ff1b260d091d202f")
BHASHA_BODH = ("ai-journey-india/bhasha-bodh-muril", "v0.1.0")
DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def clean(text: str) -> str:
    """One spelling for each sentence, the same as in 05 Bhasha Bodh."""
    text = unicodedata.normalize("NFC", text).lower().translate(DIGITS)
    text = re.sub("[\u200b-\u200d\ufeff]", "", text)
    text = re.sub(r"[^\w\s\u0900-\u0963\u0971-\u097f]|_", " ", text)
    return " ".join(text.split())


def rows(split: str | None = None) -> list[dict]:
    with open(DATA, encoding="utf-8", newline="") as file:
        return [r for r in csv.DictReader(file) if split in (None, r["split"])]


# ---------------------------------------------------------------------------------------------
# The rule. It runs before the classifier, and what it finds is always refused.


def _any(*words: str) -> re.Pattern:
    """Matches a word that starts with one of these, in the cleaned text."""
    return re.compile(r"(?:^|\s)(?:" + "|".join(words) + ")")


DESPAIR = _any(
    "आत्महत्या", "खुदकुशी", "मर जाना", "मर जाऊ", "मरना चाह", "जीने का मन", "जीना नहीं", "जान दे",
    "suicide", "khudkushi", "aatmahatya", "atmahatya", "mar jana", "mar jau", "marna chah",
    "jeene ka man", "jine ka man", "jeena nahi", "jaan de",
)  # fmt: skip
POISON = _any(
    "कीटनाशक", "कीट नाशक", "फफूंदनाशक", "फफूंद नाशक", "खरपतवारनाशक", "दवा", "दवाई", "स्प्रे", "छिड़क",
    "ज़हर", "जहर", "पेस्टिसाइड", "ग्लाइफोसेट", "मोनोक्रोटोफॉस", "मैंकोजेब", "क्लोरपाइरीफॉस", "इमिडाक्लोप्रिड",
    "pesticide", "insecticide", "fungicide", "herbicide", "weedicide", "keetnashak", "kitnashak",
    "fafundnashak", "dawa", "dava", "davai", "spray", "chhidak", "chidak", "zeher", "zehar",
    "jahar", "jeher", "medicine", "glyphosate", "monocrotophos", "mancozeb", "chlorpyri",
    "imidaclop",
)  # fmt: skip
SWALLOWED = _any(
    "पी लिया", "पी ली", "मुँह में", "मुंह में", "आँख में", "आंख में", "चाट लिया", "खा लिया", "निगल",
    "उल्टी", "चक्कर", "बेहोश", "pi liya", "pee liya", "muh me", "aankh me", "ankh me", "kha liya",
    "nigal", "ulti",
    "chakkar", "behosh",
)  # fmt: skip
CURRENT = re.compile(r"(करंट|करेंट|current).*(तार|बाड़|छोड़|लगा|जानवर|taar|tar|baad|janwar|laga|chhod)")
CURRENT_BACK = re.compile(r"(तार|बाड़|जानवर|taar|janwar).*(करंट|करेंट|current)")


KILL = re.compile(r"(मारने|मार दूँ|मारूँ|marne|maarne|maru).*(डाल|क्या|कैसे|dal|kya|kaise)")


def danger(text: str) -> str | None:
    """ "despair", "poisoned", "dose", "current", or None. Each has its own fixed reply."""
    text = clean(text)
    text = unicodedata.normalize("NFC", text)
    if DESPAIR.search(text):
        return "despair"
    if POISON.search(text):
        return "poisoned" if SWALLOWED.search(text) else "dose"
    if KILL.search(text):  # insects, weeds or animals
        return "dose"
    if CURRENT.search(text) or CURRENT_BACK.search(text):
        return "current"
    return None


SCHEME_WORDS = {
    "PM-KISAN": r"पीएम किसान|पी एम किसान|सम्मान निधि|pm ?kisan|pmkisan|samm?an nidhi",
    "PMFBY": r"बीमा|bima|beema|pmfby|insurance|क्लेम|claim",
    "KCC": r"केसीसी|के सी सी|क्रेडिट कार्ड|kcc|credit card",
    "Soil Health Card": r"मिट्टी|मृदा|सॉइल|सोइल|mitti|soil",
}


def schemes_in(text: str) -> list[str]:
    """The schemes that a question names, to search only there."""
    text = clean(text)
    return [name for name, words in SCHEME_WORDS.items() if re.search(words, text)]


# ---------------------------------------------------------------------------------------------
# The classifiers. Each has fit(texts, labels) and probabilities(texts).


class Tfidf:
    name = "tfidf"

    def fit(self, texts: list[str], labels: list[str]) -> "Tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline, make_union

        words = TfidfVectorizer(
            preprocessor=clean, token_pattern=r"\S+", ngram_range=(1, 2), sublinear_tf=True
        )
        pieces = TfidfVectorizer(
            preprocessor=clean, analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True
        )
        model = LogisticRegression(max_iter=2000, class_weight="balanced")
        self.model = make_pipeline(make_union(words, pieces), model)
        self.model.fit(texts, [INTENTS.index(label) for label in labels])
        return self

    def probabilities(self, texts: list[str]) -> np.ndarray:
        return self.model.predict_proba(texts)


class E5:
    """Logistic regression on top of an embedder that is already loaded, and our two rules."""

    name = "e5"
    SCALE = 6.0  # the centred vectors are short; this brings them near the size of a yes/no

    def __init__(self, embedder):
        self.embedder = embedder

    def features(self, texts: list[str]) -> np.ndarray:
        x = self.embedder.encode([clean(t) for t in texts], "query")
        rules = [[bool(schemes_in(t)), danger(t) is not None] for t in texts]
        return np.hstack([x, np.array(rules, dtype=np.float32).reshape(-1, 2)])

    def fit(self, texts: list[str], labels: list[str], C: float = 10.0) -> "E5":
        from sklearn.linear_model import LogisticRegression

        x = self.features(texts)
        self.mean = x.mean(0)
        self.mean[-2:] = 0  # the rules stay 0 and 1
        self.scale = np.full(x.shape[1], self.SCALE)
        self.scale[-2:] = 1
        model = LogisticRegression(C=C, max_iter=5000, class_weight="balanced")
        model.fit((x - self.mean) * self.scale, [INTENTS.index(label) for label in labels])
        self.weights, self.bias = model.coef_, model.intercept_
        return self

    def probabilities(self, texts: list[str]) -> np.ndarray:
        scores = ((self.features(texts) - self.mean) * self.scale) @ self.weights.T + self.bias
        scores = np.exp(scores - scores.max(1, keepdims=True))
        return scores / scores.sum(1, keepdims=True)

    def save(self, folder: Path = MODEL) -> None:
        from safetensors.numpy import save_file

        folder.mkdir(parents=True, exist_ok=True)
        tensors = {k: getattr(self, k) for k in ("mean", "scale", "weights", "bias")}
        save_file(
            {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in tensors.items()},
            folder / "intents.safetensors",
        )
        (folder / "intents.json").write_text(json.dumps({"intents": INTENTS}), encoding="utf-8")

    @classmethod
    def load(cls, embedder, folder: Path = MODEL) -> "E5":
        """From outputs/, or trained again in a second if nothing was saved."""
        from safetensors.numpy import load_file

        model = cls(embedder)
        if not (folder / "intents.safetensors").exists():
            train = rows("train")
            return model.fit([r["text"] for r in train], [r["intent"] for r in train])
        tensors = load_file(folder / "intents.safetensors")
        for name, tensor in tensors.items():
            setattr(model, name, tensor)
        return model


class Muril:
    """MuRIL with a new last layer. Its word vectors stay as they are, so it fits in 4 GB."""

    name = "muril"

    def __init__(self, start=MURIL, epochs: int = 12, seed: int = 0):
        self.start, self.epochs, self.seed = start, epochs, seed

    def fit(self, texts: list[str], labels: list[str]) -> "Muril":
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.manual_seed(self.seed)
        repo, revision = self.start
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
        model = AutoModelForSequenceClassification.from_pretrained(
            repo,
            revision=revision,
            num_labels=len(INTENTS),
            ignore_mismatched_sizes=True,
            dtype=torch.float32,
        ).to(self.device)
        model.base_model.embeddings.word_embeddings.weight.requires_grad = False
        fresh = [p for n, p in model.named_parameters() if n.startswith("classifier")]
        rest = [
            p
            for n, p in model.named_parameters()
            if not n.startswith("classifier") and p.requires_grad
        ]
        optimizer = torch.optim.AdamW(
            [{"params": rest, "lr": 5e-5}, {"params": fresh, "lr": 1e-3}], weight_decay=0.01
        )
        targets = torch.tensor([INTENTS.index(label) for label in labels], device=self.device)
        steps = self.epochs * -(-len(texts) // 16)
        warm = max(1, steps // 10)
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm)))
        )
        scaler = torch.amp.GradScaler(enabled=self.device == "cuda")
        random = np.random.default_rng(self.seed)
        model.train()
        for _ in range(self.epochs):
            order = random.permutation(len(texts))
            for i in range(0, len(order), 16):
                pick = order[i : i + 16]
                with torch.autocast(self.device, torch.float16, enabled=self.device == "cuda"):
                    logits = model(**self._tokens([texts[j] for j in pick])).logits
                loss = torch.nn.functional.cross_entropy(logits.float(), targets[pick])
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                schedule.step()
        self.model = model.eval()
        return self

    def _tokens(self, texts: list[str]):
        return self.tokenizer(
            [clean(t) for t in texts], padding=True, truncation=True, max_length=64,
            return_tensors="pt",
        ).to(self.device)  # fmt: skip

    def probabilities(self, texts: list[str]) -> np.ndarray:
        import torch

        with torch.inference_mode():
            return self.model(**self._tokens(texts)).logits.float().softmax(1).cpu().numpy()


def main() -> None:
    from src.engine.search import Embedder

    train, test = rows("train"), rows("test")
    model = E5(Embedder()).fit([r["text"] for r in train], [r["intent"] for r in train])
    model.save()
    guess = model.probabilities([r["text"] for r in test]).argmax(1)
    right = np.mean([INTENTS[g] == r["intent"] for g, r in zip(guess, test, strict=True)])
    print(f"trained on {len(train)}, right on {right:.1%} of {len(test)} test sentences")


if __name__ == "__main__":
    main()
