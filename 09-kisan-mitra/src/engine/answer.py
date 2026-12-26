"""Write the answer from the sections that the search found, and check it before it is sent.

Qwen3.5-4B, as in 06 Samvidhan Saathi. It reads each section twice: the official text, and our own
short Hindi version of it (`data/schemes/hindi.csv`). Its answer is only sent if

- it cites a section that it was given, and no other,
- every number in it stands in the question or in a section that it cites,
- it is in Devanagari, or the voice couldn't read it.

A citation alone proves little. In our first run, without the Hindi versions, the model sometimes
cited the right section and said the opposite of it. These checks can't catch that, so somebody
has to read the answers of the golden set.
"""

import re
import time
from dataclasses import dataclass, field

from src.engine.intents import DIGITS
from src.engine.schemes import SCHEMES

LLM = ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")  # Apache-2.0
SECTIONS = 4  # how many sections the model reads
MAX_NEW_TOKENS = 200
WITHHELD = "we may not publish the section"

SYSTEM_PROMPT = """You help Indian farmers understand government schemes. The farmer will HEAR \
your answer, so write the way people speak.

Rules:
1. Use ONLY the official sections in the message. Add nothing that you know from elsewhere.
2. Each section has a Hindi version. Say it in the same simple words, and only the part that \
answers the question.
3. Write Hindi in Devanagari letters, also when the question is in Latin letters. One to three \
short sentences, no list, no markdown. Start with the answer itself.
4. After the answer, cite the section that it comes from, exactly as it is labelled, for example \
[PM-KISAN, 10.1] or [KCC, How to apply]. Every answer needs a citation. Don't talk about the \
sections in the answer.
5. If the answer depends on a condition, say the condition.
6. Copy numbers, amounts and dates exactly. Never promise that this farmer will get the money.
7. If no section answers exactly this question, write only: NO_ANSWER. A section about the same \
scheme is not enough: a question about one time limit is not answered by another time limit.

The schemes: {schemes}.""".format(schemes="; ".join(f"{k} = {v}" for k, v in SCHEMES.items()))

CITATION = re.compile(
    r"\[\s*(" + "|".join(re.escape(s) for s in sorted(SCHEMES, key=len, reverse=True)) + r")"
    r"\s*[,:]\s*([^\[\]]+?)\s*\]",
    re.IGNORECASE,
)


def label(chunk: dict) -> str:
    return f"[{chunk['id']}]"


def block(chunk: dict, max_chars: int = 900) -> str:
    text = chunk["text"]
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] + " ..."
    note = f"\nNote: {chunk['note']}" if chunk["note"] else ""
    return f"{label(chunk)} {chunk['title']}{note}\nOfficial text: {text}\nHindi: {chunk['hindi']}"


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    blocks = "\n\n".join(block(chunk) for chunk in chunks)
    user = (
        f"Official sections:\n\n{blocks}\n\nThe farmer's question: {question}\n\n"
        "Answer in simple Hindi in Devanagari letters (हिंदी में), then the citation."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _key(scheme: str, section: str) -> str:
    section = re.sub(r"^(section|para|धारा|पैरा|§)\s*", "", section.strip(), flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", f"{scheme}, {section}").lower()


def numbers(text: str) -> set[str]:
    text = re.sub(r"(?<=\d),(?=\d)", "", text.translate(DIGITS))
    return {re.sub(r"\.0+$", "", n).lstrip("0") or "0" for n in re.findall(r"\d+(?:\.\d+)?", text)}


def check(raw: str, question: str, chunks: list[dict]) -> tuple[str, list[str], str]:
    """The Hindi answer, the sections it cites, and what is wrong with it ("" if nothing)."""
    if "NO_ANSWER" in raw:
        return "", [], "the sections don't answer it"
    # The model often writes बीमा (insurance) as भीमा, which the voice would read as a name.
    text = without_citations(finished(raw.replace("*", "").replace("भीमा", "बीमा")))
    names = list(dict.fromkeys(_key(m[1], m[2]) for m in CITATION.finditer(raw)))
    given = {chunk["id"].lower(): chunk for chunk in chunks}
    if any(name not in given for name in names):
        return text, [], "it cites a section it was not given"
    if not names or not text:
        return text, [], "it cites nothing"
    cited = [given[name]["id"] for name in names]
    known = numbers(question + " " + " ".join(block(given[name], 10_000) for name in names))
    if numbers(text) - known:
        return text, cited, "it says a number that is not in the section"
    letters = re.findall(r"[a-zA-Z\u0900-\u097f]", text)
    if sum("\u0900" <= x <= "\u097f" for x in letters) < 0.6 * len(letters):
        return text, cited, "it is not in Devanagari"
    return text, cited, ""


# "यह जानकारी [PM-KISAN, 2] से मिलती है।" says nothing once the label is gone.
ABOUT_THE_SECTION = re.compile(r"(?:यह|इसका|इसकी|इसके)\s[^।\[]*\[[^\]]*\][^।\[]*[^\s।\[][^।\[]*।")


def without_citations(text: str) -> str:
    text = ABOUT_THE_SECTION.sub("", text)
    text = re.sub(r"\s*\[[^\[\]]*\]", "", text)
    return re.sub(r"\s+([।,.?!])", r"\1", re.sub(r"\s+", " ", text)).strip()


@dataclass
class Answer:
    text: str | None  # None: the sections don't answer it, or a check failed
    cited: list[str] = field(default_factory=list)
    found: list[str] = field(default_factory=list)  # what the search gave the model
    reason: str = ""  # why there is no text
    raw: str = ""
    seconds: float = 0.0


class Generator:
    """Qwen3.5-4B: 4-bit on a 4 GB laptop GPU, bfloat16 on the Space."""

    def __init__(self, four_bit: bool = True, model: tuple[str, str] = LLM):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model[0], revision=model[1])
        options: dict = {"dtype": torch.bfloat16}
        if four_bit:
            from transformers import BitsAndBytesConfig

            options = {
                "dtype": torch.float16,
                "device_map": {"": 0},
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                ),
            }
        # use_kernels=False: the fast kernels need Triton, which Windows doesn't have (see 06).
        self.model = AutoModelForCausalLM.from_pretrained(
            model[0], revision=model[1], use_kernels=False, **options
        )
        if not four_bit:
            self.model = self.model.to("cuda")
        self.model.eval()

    def write(self, messages: list[dict], max_new_tokens: int = MAX_NEW_TOKENS) -> str:
        """Always the most likely next token, so the same question gets the same answer."""
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = self.tokenizer(prompt, return_tensors="pt")["input_ids"].to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(
                ids,
                attention_mask=self.torch.ones_like(ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        text = self.tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()
        return re.sub(r"^<think>\s*</think>\s*", "", text)


def finished(text: str) -> str:
    """Without a last sentence that was cut off in the middle."""
    if not text or re.search(r"[।.!?\]]\s*$", text):
        return text
    ends = [m.end() for m in re.finditer(r"[।!?](\s*\[[^\]]*\])*", text)]
    return text[: ends[-1]] if ends else text


def answer(question: str, search, generator) -> Answer:
    start = time.perf_counter()
    chunks = search.find(question, k=SECTIONS)
    found = [chunk["id"] for chunk in chunks]
    if not chunks:
        return Answer(None, found=found, reason="nothing found")
    if chunks[0].get("withheld"):  # on data/search_dev.csv: 17 of 19 such questions, 1 of 12 others
        seconds = time.perf_counter() - start
        return Answer(None, found=found, reason=WITHHELD, seconds=seconds)
    chunks = [chunk for chunk in chunks if not chunk.get("withheld")]
    raw = generator.write(build_messages(question, chunks))
    text, cited, reason = check(raw, question, chunks)
    seconds = time.perf_counter() - start
    return Answer(None if reason else text, cited, found, reason, raw, seconds)
