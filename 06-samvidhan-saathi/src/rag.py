"""Find the Articles with embeddings, then let a small language model answer from them, citing them.

1. **Embeddings:** multilingual-e5-small turns a question and every chunk into 384 numbers each,
   so that texts with the same meaning lie close together, even across languages: a Hindi question
   lands near the English Article that answers it.
2. **Hybrid search:** we also ask BM25 and merge the two rankings (reciprocal rank fusion). A small
   reranker can then read each question and chunk together and sort the top ones again.
3. **Generation:** the best chunks go into a prompt that allows the model to use nothing else, to
   cite every sentence as [Art. N], to answer in the question's language, and to refuse when the
   chunks don't answer the question.
"""

import re
import time
from dataclasses import dataclass, field

import numpy as np

from src.bm25 import BM25
from src.constitution import passage

EMBEDDER_ID = "intfloat/multilingual-e5-small"  # MIT
EMBEDDER_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
RERANKER_ID = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"  # Apache-2.0
RERANKER_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
LLM_ID = "Qwen/Qwen3.5-4B"  # Apache-2.0
LLM_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
INDEX_REPO = "ai-journey-india/samvidhan-saathi-index"
INDEX_VERSION = "v0.1.0"

MODES = ("bm25", "dense", "hybrid", "hybrid+rerank")
DEFAULT_MODE = "hybrid"  # what the app uses: chosen in 03_evaluation.ipynb


def is_hindi(text: str) -> bool:
    """A question with any Devanagari letter is answered in Hindi."""
    return bool(re.search(r"[\u0900-\u097f]", text))


# ---------------------------------------------------------------------------------------------
# Embeddings


class Embedder:
    """multilingual-e5-small: mean of the last layer, normalised, so a dot product is the cosine.

    e5 was trained with "query: " in front of questions and "passage: " in front of documents, and
    works best when we do the same.
    """

    def __init__(self, model_id: str = EMBEDDER_ID, revision: str = EMBEDDER_REVISION, device=None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device or "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModel.from_pretrained(model_id, revision=revision).to(self.device).eval()

    def encode(self, texts: list[str], kind: str, batch_size: int = 32) -> np.ndarray:
        assert kind in ("query", "passage")
        out = []
        for i in range(0, len(texts), batch_size):
            batch = [f"{kind}: {t}" for t in texts[i : i + batch_size]]
            tokens = self.tokenizer(
                batch, padding=True, truncation=True, max_length=512, return_tensors="pt"
            ).to(self.device)
            with self.torch.inference_mode():
                hidden = self.model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            mean = (hidden * mask).sum(1) / mask.sum(1)
            out.append(self.torch.nn.functional.normalize(mean, dim=-1).float().cpu().numpy())
        return np.concatenate(out)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(f"passage: {text}")["input_ids"])


class Reranker:
    """A cross-encoder reads the question and one chunk together and gives one relevance score.

    Slower than comparing two vectors, so it only sorts the few chunks the search found.
    """

    def __init__(self, model_id: str = RERANKER_ID, revision: str = RERANKER_REVISION, device=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision)
            .to(self.device)
            .eval()
        )

    def score(self, question: str, passages: list[str]) -> np.ndarray:
        tokens = self.tokenizer(
            [question] * len(passages),
            passages,
            padding=True,
            truncation="only_second",
            max_length=512,
            return_tensors="pt",
        ).to(self.device)
        with self.torch.inference_mode():
            logits = self.model(**tokens).logits
        return logits[:, 0].float().cpu().numpy()


# ---------------------------------------------------------------------------------------------
# Search


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: each list gives 1 / (k + rank) to every document on it.

    It only looks at ranks, so we don't have to make BM25 scores and cosines comparable.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])


@dataclass
class Retriever:
    chunks: list[dict]
    embeddings: np.ndarray  # one normalised row per chunk
    embedder: Embedder
    reranker: Reranker | None = None
    bm25: BM25 = field(init=False)

    def __post_init__(self):
        self.passages = [passage(c) for c in self.chunks]
        self.bm25 = BM25(self.passages)

    def dense(self, question: str, k: int) -> list[tuple[int, float]]:
        query = self.embedder.encode([question], "query")[0]
        sims = self.embeddings @ query
        top = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in top]

    def search(self, question: str, mode: str = "hybrid", k: int = 5) -> list[tuple[int, float]]:
        """The k best chunks for one question, as (chunk index, score)."""
        if mode == "bm25":
            return self.bm25.search(question, k)
        if mode == "dense":
            return self.dense(question, k)
        pool = 30  # each method proposes this many; fusion and the reranker choose from them
        fused = rrf(
            [
                [i for i, _ in self.dense(question, pool)],
                [i for i, _ in self.bm25.search(question, pool)],
            ]
        )
        if mode == "hybrid":
            return fused[:k]
        if mode == "hybrid+rerank":
            if self.reranker is None:
                raise ValueError("hybrid+rerank needs a reranker")
            candidates = [i for i, _ in fused[:20]]
            scores = self.reranker.score(question, [self.passages[i] for i in candidates])
            order = np.argsort(-scores)[:k]
            return [(candidates[i], float(scores[i])) for i in order]
        raise ValueError(f"unknown mode {mode!r}, expected one of {MODES}")


def articles_of(hits: list[tuple[int, float]], chunks: list[dict]) -> list[str]:
    """Ranked Articles from ranked chunks: an Article takes the place of its best chunk."""
    seen: list[str] = []
    for i, _ in hits:
        if chunks[i]["article"] not in seen:
            seen.append(chunks[i]["article"])
    return seen


# ---------------------------------------------------------------------------------------------
# The prompt

REFUSAL = {
    "en": "I can't answer this from the Articles of the Constitution I was given.",
    "hi": "मुझे दिए गए संविधान के अनुच्छेदों से मैं इसका उत्तर नहीं दे सकता।",
}

SYSTEM_PROMPT = f"""You answer questions about the Constitution of India for ordinary citizens.

Rules:
1. Use ONLY the Articles given in the message. Do not add anything you know from elsewhere.
2. End every sentence with the Article it comes from, written exactly like [Art. 21] or \
[Art. 21A]. For the Preamble write [Preamble].
3. If the question is in Hindi, answer in simple Hindi, in Devanagari. If it is in English, answer \
in English. Keep the citations as [Art. N] in both languages.
4. If the Articles given do not answer the question, reply with exactly one sentence and nothing \
else. For an English question: "{REFUSAL["en"]}" For a Hindi question: "{REFUSAL["hi"]}"
5. Be short: at most four sentences. Say what the text says. Do not give legal advice."""


def context_block(chunk: dict, max_chars: int = 1500) -> str:
    label = "[Preamble]" if chunk["article"] == "Preamble" else f"[Art. {chunk['article']}]"
    text = passage(chunk)
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] + " ..."
    return f"{label}\n{text}"


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    blocks = "\n\n".join(context_block(c) for c in chunks)
    user = f"Articles:\n\n{blocks}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


CITATION = re.compile(
    r"\[\s*(?:Art(?:icle)?\.?|अनुच्छेद)\s*([0-9]+[A-Z]*(?:-[A-Z]+)?)[^\]]*\]|\[Preamble\]"
)


def citations(answer: str) -> list[str]:
    """The Articles an answer cites, in order, without repeats."""
    found: list[str] = []
    for m in CITATION.finditer(answer):
        article = m.group(1) or "Preamble"
        if article not in found:
            found.append(article)
    return found


def is_refusal(answer: str) -> bool:
    plain = re.sub(r"\s+", " ", answer).strip().strip('"').lower()
    return any(r.lower().rstrip("।.") in plain for r in REFUSAL.values())


# ---------------------------------------------------------------------------------------------
# Generation


class Generator:
    """A small instruct model. On a 4 GB laptop GPU in 4-bit; on a Space in bfloat16."""

    def __init__(
        self,
        model_id: str = LLM_ID,
        revision: str = LLM_REVISION,
        four_bit: bool = True,
        device: str = "cuda",
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        kwargs = {"dtype": torch.bfloat16}
        if four_bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
            kwargs["dtype"] = torch.float16
            kwargs["device_map"] = {"": 0}
        # Qwen3.5 has fast kernels for its linear attention on the Hub. They need Triton, which our
        # Windows laptop lacks, so we only try them on the Space, and fall back if they don't load.
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, revision=revision, use_kernels=not four_bit, **kwargs
            )
        except Exception:  # noqa: BLE001: any failure to load a kernel
            if four_bit:
                raise
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, revision=revision, use_kernels=False, **kwargs
            )
        if not four_bit:
            self.model = self.model.to(device)
        self.model.eval()

    def prompt_tokens(self, messages: list[dict]) -> int:
        return len(self._encode(messages)[0])

    def _encode(self, messages: list[dict]):
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return self.tokenizer(text, return_tensors="pt")["input_ids"]

    def generate(self, messages: list[dict], max_new_tokens: int = 200) -> dict:
        """Greedy decoding, temperature 0 in effect: the same question gets the same answer."""
        ids = self._encode(messages).to(self.model.device)
        start = time.perf_counter()
        with self.torch.inference_mode():
            out = self.model.generate(
                ids,
                attention_mask=self.torch.ones_like(ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        if ids.is_cuda:
            self.torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        new = out[0, ids.shape[1] :]
        text = self.tokenizer.decode(new, skip_special_tokens=True).strip()
        text = re.sub(r"^<think>\s*</think>\s*", "", text)
        return {
            "text": text,
            "prompt_tokens": int(ids.shape[1]),
            "new_tokens": int(new.shape[0]),
            "seconds": seconds,
        }


def answer(
    question: str,
    retriever: Retriever,
    generator: Generator,
    mode: str = "hybrid",
    k_context: int = 4,
    max_new_tokens: int = 200,
) -> dict:
    """Search, then generate from the chunks found. Returns the answer, citations and timings."""
    start = time.perf_counter()
    hits = retriever.search(question, mode=mode, k=k_context)
    chunks = [retriever.chunks[i] for i, _ in hits]
    search_seconds = time.perf_counter() - start
    result = generator.generate(build_messages(question, chunks), max_new_tokens=max_new_tokens)
    return {
        "question": question,
        "answer": result["text"],
        "cited": citations(result["text"]),
        "refused": is_refusal(result["text"]),
        "retrieved": articles_of(hits, retriever.chunks),
        "chunks": chunks,
        "search_seconds": search_seconds,
        "generate_seconds": result["seconds"],
        "prompt_tokens": result["prompt_tokens"],
        "new_tokens": result["new_tokens"],
    }


# ---------------------------------------------------------------------------------------------
# The index on the Hub: the chunks and their embeddings, so that the Space doesn't embed anything


def save_index(chunks: list[dict], embeddings: np.ndarray, folder) -> None:
    """Write chunks.jsonl, embeddings.safetensors and manifest.json into one folder."""
    import json
    from pathlib import Path

    from safetensors.numpy import save_file

    from src.constitution import LAST_AMENDMENT, OFFICIAL_EDITION, OFFICIAL_URL, write_jsonl

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    write_jsonl(chunks, folder / "chunks.jsonl")
    save_file({"embeddings": embeddings.astype(np.float32)}, folder / "embeddings.safetensors")
    manifest = {
        "embedder": EMBEDDER_ID,
        "embedder_revision": EMBEDDER_REVISION,
        "passage_prefix": "passage: ",
        "query_prefix": "query: ",
        "chunks": len(chunks),
        "dimensions": int(embeddings.shape[1]),
        "source": OFFICIAL_URL,
        "edition": OFFICIAL_EDITION,
        "last_amendment": LAST_AMENDMENT,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_index(folder=None, repo: str = INDEX_REPO, revision: str = INDEX_VERSION):
    """The chunks and embeddings, from a local folder or from the Hub at a fixed version."""
    import json
    from pathlib import Path

    from safetensors.numpy import load_file

    if folder is None:
        from huggingface_hub import snapshot_download

        folder = snapshot_download(repo, revision=revision)
    folder = Path(folder)
    lines = (folder / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    chunks = [json.loads(line) for line in lines if line]
    embeddings = load_file(folder / "embeddings.safetensors")["embeddings"]
    assert len(chunks) == len(embeddings), "chunks and embeddings don't match"
    return chunks, embeddings
