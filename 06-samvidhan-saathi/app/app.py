"""Samvidhan Saathi: ask about the Constitution of India in English or Hindi, get the Article.

Runs as a Gradio Space on ZeroGPU. Only the language model uses the GPU. The search runs on the CPU
and costs no GPU quota, and "Quote only" never touches the GPU at all.
"""

import html
import os
import re
import sys
import time
from pathlib import Path

try:
    import spaces  # on ZeroGPU this has to come before torch
except ImportError:  # only needed on Hugging Face
    spaces = None

import gradio as gr

# On the Space, src/ and common/ sit next to this file. In the repo they are one and two levels up.
HERE = Path(__file__).resolve().parent
for path in (HERE, HERE.parent):
    sys.path.insert(0, str(path))

from common import get_logger  # noqa: E402
from src import rag  # noqa: E402
from src.bm25 import quote  # noqa: E402
from src.constitution import heading  # noqa: E402

ON_SPACE = bool(os.getenv("SPACE_ID"))
# On ZeroGPU every model sits on the GPU and runs inside the one @spaces.GPU call: running e5 on the
# CPU in the main process, next to a model on ZeroGPU's emulated CUDA, left the worker with no GPU.
# On a laptop e5 and the reranker stay on the CPU, so the 4 GB GPU holds the language model.
SEARCH_DEVICE = "cuda" if ON_SPACE else "cpu"
QUOTE, EXPLAIN = "Quote only (BM25)", "Explain (RAG + LLM)"
MAX_QUESTION = 300  # characters: one question at a time
MAX_NEW_TOKENS = 200  # about four sentences in Hindi; keeps each answer's GPU time short
GPU_SECONDS = 30  # the most an answer may take on the GPU; we measured 1 to 8 s

log = get_logger("samvidhan-saathi.app")
state: dict = {}


def retriever() -> rag.Retriever:
    """The index from the Hub at a fixed version (or from INDEX_DIR), with e5 and the reranker."""
    if "retriever" not in state:
        chunks, embeddings = rag.load_index(os.getenv("INDEX_DIR"))
        rerank = rag.DEFAULT_MODE == "hybrid+rerank"
        reranker = rag.Reranker(device=SEARCH_DEVICE) if rerank else None
        state["retriever"] = rag.Retriever(
            chunks, embeddings, rag.Embedder(device=SEARCH_DEVICE), reranker=reranker
        )
    return state["retriever"]


def generator() -> rag.Generator:
    """bfloat16 on the Space's GPU; 4-bit on a small laptop GPU."""
    if "generator" not in state:
        import torch

        if not (ON_SPACE or torch.cuda.is_available()):
            raise RuntimeError("no GPU here")
        state["generator"] = rag.Generator(four_bit=not ON_SPACE)
    return state["generator"]


def on_gpu(duration: int):
    """@spaces.GPU on ZeroGPU; nothing at all anywhere else."""
    return spaces.GPU(duration=duration) if spaces is not None else (lambda f: f)


@on_gpu(duration=GPU_SECONDS)
def search_and_answer(question: str) -> dict:
    """Find four chunks and answer from them: the only part of the app that uses the GPU."""
    start = time.perf_counter()
    r = retriever()
    hits = r.search(question, mode=rag.DEFAULT_MODE, k=4)
    chunks = [r.chunks[i] for i, _ in hits]
    search_seconds = time.perf_counter() - start
    result = generator().generate(rag.build_messages(question, chunks), MAX_NEW_TOKENS)
    return {**result, "chunks": chunks, "search_seconds": search_seconds}


if ON_SPACE:  # load at start, not on the first question: ZeroGPU asks for this
    retriever()
    generator()


# ---------------------------------------------------------------------------------------------
# Showing an answer


def anchor(article: str) -> str:
    return "src-" + re.sub(r"[^0-9A-Za-z-]", "", article)


def link_citations(answer: str) -> str:
    """Escape the answer and turn each [Art. N] into a link to its quoted text below."""
    text = html.escape(answer)

    def link(m: re.Match) -> str:
        article = m.group(1) or "Preamble"
        return f'<a href="#{anchor(article)}">{m.group(0)}</a>'

    return rag.CITATION.sub(link, text).replace("\n", "<br>")


def sources(chunks: list[dict], cited: list[str]) -> str:
    """The quoted text of every chunk used, the cited ones first and open."""
    order = sorted(chunks, key=lambda c: (c["article"] not in cited, chunks.index(c)))
    parts, seen = [], set()
    for c in order:
        opened = " open" if c["article"] in cited else ""
        first = c["article"] not in seen
        seen.add(c["article"])
        notes = ""
        if c.get("notes"):
            items = "".join(f"<li>{html.escape(n)}</li>" for n in c["notes"])
            notes = f"<p><b>Amendment notes</b></p><ul>{items}</ul>"
        id_attr = f' id="{anchor(c["article"])}"' if first else ""
        summary = html.escape(heading(c))
        parts.append(
            f"<details{opened}{id_attr}><summary>{summary}</summary>"
            f"<blockquote>{html.escape(c['text'])}</blockquote>{notes}</details>"
        )
    return "".join(parts)


def page(answer_html: str, chunks: list[dict], cited: list[str], footer: str) -> str:
    quoted = sources(chunks, cited) if chunks else ""
    title = "<h3>Source text · मूल पाठ</h3>" if quoted else ""
    return f"<div class='answer'>{answer_html}</div>{title}{quoted}<p><small>{footer}</small></p>"


NO_MATCH = (
    "No Article matched the words of your question well enough. Quote only reads English words, so "
    "for a question in Hindi choose Explain.<br>कोई अनुच्छेद आपके प्रश्न के शब्दों से पर्याप्त मेल नहीं "
    "खाता। केवल उद्धरण (Quote only) अंग्रेज़ी शब्द पढ़ता है, इसलिए हिंदी प्रश्न के लिए Explain चुनें।"
)
NO_GPU = (
    "The GPU isn't available right now (the free daily GPU time may be used up; logging in to "
    "Hugging Face gives more). Here is the best-matching Article instead.<br>अभी GPU उपलब्ध नहीं है "
    "(आज का मुफ़्त GPU समय शायद खत्म हो गया है)। इसके बदले सबसे मेल खाता अनुच्छेद नीचे है।"
)


def answer_quote(question: str, note: str = "") -> str:
    r = retriever()
    start = time.perf_counter()
    result = quote(question, r.bm25, r.chunks)
    seconds = time.perf_counter() - start
    footer = f"Quote only: BM25 on the CPU, {seconds * 1000:.0f} ms. No GPU used."
    if result["answer"] is None:
        return page(
            f"<p>{note}</p><p>{NO_MATCH}</p>" if note else f"<p>{NO_MATCH}</p>", [], [], footer
        )
    best = result["chunks"][0]
    text = f"<p>The best-matching Article is <a href='#{anchor(best['article'])}'>"
    text += f"[Art. {html.escape(best['article'])}]</a>, quoted below word for word.</p>"
    return page(
        f"<p>{note}</p>{text}" if note else text, result["chunks"], [best["article"]], footer
    )


def answer_explain(question: str) -> str:
    start = time.perf_counter()
    try:
        result = search_and_answer(question)
    except Exception as exc:  # the GPU quota is used up, or there is no GPU here
        log.warning("search and answer failed: %s", type(exc).__name__)
        return answer_quote(question, note=NO_GPU)
    seconds = time.perf_counter() - start
    chunks = result["chunks"]
    cited = rag.citations(result["text"])
    known = {c["article"] for c in chunks}
    if any(a not in known for a in cited):
        log.warning("an answer cited an Article it was not given")
    where = "on the GPU" if ON_SPACE else "here"
    footer = (
        f"Explain: {seconds:.1f} s in all, of which search {result['search_seconds']:.1f} s and "
        f"answer {result['seconds']:.1f} s {where}, {result['new_tokens']} tokens. "
        f"Model {rag.LLM_ID}."
    )
    if rag.is_refusal(result["text"]):
        return page(f"<p>{html.escape(result['text'])}</p>", [], [], footer)
    return page(f"<p>{link_citations(result['text'])}</p>", chunks, cited, footer)


def ask(question: str, mode: str) -> str:
    question = (question or "").strip()
    if not question:
        return "<p>Type a question first. · पहले एक प्रश्न लिखें।</p>"
    if len(question) > MAX_QUESTION:
        return f"<p>Please ask one short question, under {MAX_QUESTION} characters.</p>"
    log.info("question: mode=%s, %d characters", mode, len(question))  # never the text itself
    return answer_quote(question) if mode == QUOTE else answer_explain(question)


# ---------------------------------------------------------------------------------------------
# The page

EXAMPLES = [
    ["Who appoints the Governor of a State?", EXPLAIN],
    ["क्या अल्पसंख्यक अपने स्कूल चला सकते हैं?", EXPLAIN],
    ["Which amendment inserted the right to education?", EXPLAIN],
    ["Is there freedom of religion?", QUOTE],
    ["Who won the IPL?", EXPLAIN],
]

CSS = """
.answer { font-size: 1.05rem; }
details { border: 1px solid var(--border-color-primary); border-radius: 8px; padding: 6px 10px;
  margin: 6px 0; }
blockquote { margin: 8px 0; white-space: pre-wrap; }
"""

with gr.Blocks(title="Samvidhan Saathi") as demo:
    gr.Markdown(
        "# Samvidhan Saathi · संविधान साथी\n"
        "Ask about the Constitution of India in English or Hindi. The answer cites the Article, "
        "and the Article's text is quoted below it.  \n"
        "भारत के संविधान के बारे में अंग्रेज़ी या हिंदी में पूछें।\n\n"
        "**Educational tool, not legal advice.** · **यह शैक्षिक उपकरण है, कानूनी सलाह नहीं।**  \n"
        "The text is the official one as on 10 September 2026; later amendments are missing. "
        "Your question is sent to this Space to be answered. We don't keep it."
    )
    question = gr.Textbox(
        label="Your question · आपका प्रश्न",
        placeholder="For example: Who appoints the Governor of a State?",
        max_length=MAX_QUESTION,
    )
    mode = gr.Radio(
        [QUOTE, EXPLAIN],
        value=EXPLAIN,
        label="How to answer",
        info="Quote only finds the best Article with keywords and quotes it, without a GPU. "
        "Explain lets a small language model answer from the Articles it finds, and cite them.",
    )
    ask_button = gr.Button("Ask · पूछें", variant="primary")
    output = gr.HTML()
    ask_button.click(ask, [question, mode], output)
    question.submit(ask, [question, mode], output)
    gr.Examples(
        EXAMPLES,
        [question, mode],
        output,
        fn=ask,
        cache_examples=ON_SPACE,
        cache_mode="lazy",
    )
    gr.Markdown(
        "Built by Raj Patil and Bhavesh Patil as part of [ai-journey]"
        "(https://github.com/bhaveshvinodpatil20/ai-journey/tree/main/06-samvidhan-saathi). "
        "Search index and model card: [ai-journey-india/samvidhan-saathi-index]"
        "(https://huggingface.co/ai-journey-india/samvidhan-saathi-index)."
    )

if __name__ == "__main__":
    demo.launch(css=CSS)
