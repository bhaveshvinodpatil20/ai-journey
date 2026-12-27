"""The scheme knowledge: official pages, cut into sections that an answer can cite.

`data/schemes/sources.csv` lists the documents and `data/schemes/sections.csv` says where each
section starts and ends. **The official text itself is not in git:** the terms of some of the
websites ask for permission before it is published again. This module downloads the documents into
`data/raw/schemes/` and cuts the sections out, so everybody gets the same chunks.

Each section also has a short text in simple Hindi, **in our own words**. The language model reads
it next to the official text, because it made mistakes when it had to put the English of a law into
Hindi by itself. People can check 65 short texts once; nobody can check every answer. The Hindi
follows its section closely, so it is as public as its source: `data/schemes/hindi_public.csv` is in
git, and `data/private/hindi.csv` is not. Ask Raj or Bhavesh for that file.

**Two indexes.** `public` in sources.csv says whether the terms let us publish a document's text.
The public index has only those sections, and it is the default everywhere. The private one has all
of them and stays on our own computers: `KISAN_INDEX=private`, or `--local --private` for the API.
Building the public one never opens the private Hindi or a document that we may not publish.

python -m src.engine.schemes             # download what is missing, check, write the public index
python -m src.engine.schemes --private   # the private one, which needs data/private/hindi.csv
python -m src.engine.schemes --private --verify   # also read every PDF with a second program
"""

import csv
import hashlib
import json
import os
import re
import sys
import unicodedata
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
RAW = DATA / "raw" / "schemes"
PRIVATE_HINDI = DATA / "private" / "hindi.csv"  # not in git: never publish this file
CHUNKS = {
    "public": RAW / "chunks-public.jsonl",
    "private": RAW / "chunks.jsonl",  # every section: never publish this file
}
SCHEMES = {
    "PM-KISAN": "पीएम किसान सम्मान निधि (किसान सम्मान निधि)",
    "PMFBY": "प्रधानमंत्री फसल बीमा योजना",
    "KCC": "किसान क्रेडिट कार्ड",
    "Soil Health Card": "मृदा स्वास्थ्य कार्ड (सॉइल हेल्थ कार्ड)",
}
# Where a farmer can read more, when we have no section that answers. Home pages only.
SITES = {
    "PM-KISAN": "https://pmkisan.gov.in/",
    "PMFBY": "https://pmfby.gov.in/",
    "KCC": "https://www.rbi.org.in/",
    "Soil Health Card": "https://soilhealth.dac.gov.in/",
}

# Lines that stand on every page and are not part of the text.
PAGE_LINES = re.compile(
    r"^\s*(www\.pmfby\.gov\.in|Operational Guidelines 2023( of PMFBY)?)?\s*\d{0,3}\s*$", re.M
)
# The PM-KISAN FAQ is a scan, and its hidden text has reading mistakes. We compared the sections we
# use with the pictures of the pages, and these are all the corrections they need.
FAQ_FIXES = {
    "PIV-Kisan": "PM-Kisan",
    "PIV-KISAN": "PM-KISAN",
    "PI\\/-Kisan": "PM-Kisan",
    "PI\\\\/-Kisan": "PM-Kisan",
    "informatron": "information",
    "requlred": "required",
    "lr/eghalaya": "Meghalaya",
    "31't N/arch": "31st March",
    "ln these": "In these",
    "lf the": "If the",
    "lD Card": "ID Card",
    "authoritres": "authorities",
    "[\\tlobile": "Mobile",
    "SlVlS": "SMS",
    "www. pmkisan.qov. in": "www.pmkisan.gov.in",
    "uploadrng": "uploading",
    "lfduk I": "/ Taluk /",
    "17. ls any": "17. Is any",
    "18. ls any": "18. Is any",
    "P[\\/-Kisan": "PM-Kisan",
    "time{o-time": "time-to-time",
    "farmers'family": "farmers' family",
    "etc.) Bank Account Number": "etc.) (iii) Bank Account Number",
    " Mobile number - though": " (iv) Mobile number - though",
    "(ii) (iii) Beneficiary Status": "(iii) Beneficiary Status",
    "options / links:- New Farmer's": "options / links:- (i) New Farmer's",
    "for payment. Edit Aadhaar": "for payment. (ii) Edit Aadhaar",
}

# Question 18 and two list numbers stand in the wrong place in the hidden text of question 20. The
# place is given as in sections.csv, because we may not quote the FAQ.
FAQ_MISPLACED = ("205:ea23130f3001", "Number and")


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def sources() -> dict[str, dict]:
    return {row["key"]: row for row in read_csv(DATA / "schemes" / "sources.csv")}


def sections() -> list[dict]:
    return read_csv(DATA / "schemes" / "sections.csv")


def names() -> list[str]:
    """What an answer can cite, for example "PMFBY, 5.1"."""
    return [f"{row['scheme']}, {row['section']}" for row in sections()]


def public_sources() -> set[str]:
    return {key for key, row in sources().items() if row["public"] == "yes"}


def summaries(index: str = "public") -> dict[str, str]:
    """Our Hindi for each section. Only the private index reads the private file."""
    rows = read_csv(DATA / "schemes" / "hindi_public.csv")
    if index == "private":
        if not PRIVATE_HINDI.exists():
            raise FileNotFoundError(
                f"{PRIVATE_HINDI} is missing. It is not in git, because it follows documents"
                " that we may not publish. Ask Raj or Bhavesh for it, or use the public index."
            )
        rows += read_csv(PRIVATE_HINDI)
    return {row["id"]: row["hindi"] for row in rows}


# ---------------------------------------------------------------------------------------------
# From a document to plain text


class _Text(HTMLParser):
    BREAKS = {"p", "br", "div", "li", "tr", "td", "th", "h1", "h2", "h3", "h4"}

    def __init__(self):
        super().__init__()
        self.parts, self.hidden = [], 0

    def handle_starttag(self, tag, attrs):
        self.hidden += tag in ("script", "style")
        if tag in self.BREAKS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        self.hidden -= tag in ("script", "style")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def html_text(data: bytes) -> str:
    parser = _Text()
    parser.feed(data.decode("utf-8", "replace"))
    return "".join(parser.parts)


def pdf_text(path: Path) -> str:
    import pypdfium2

    document = pypdfium2.PdfDocument(str(path))
    pages = [page.get_textpage().get_text_range().replace("\r\n", "\n") for page in document]
    return "\n".join(PAGE_LINES.sub("", page) for page in pages)


def tidy(text: str) -> str:
    """One space between words, and none of the invisible marks that PDFs hide in a word."""
    text = re.sub("[\u00ad\u200b\ufffe\ufeff]", "", text).replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def document_text(key: str, path: Path) -> str:
    text = tidy(pdf_text(path) if path.suffix == ".pdf" else html_text(path.read_bytes()))
    if key == "pmkisan_faq":
        for wrong, right in FAQ_FIXES.items():
            text = text.replace(wrong, right)
        a, b = locate(text, FAQ_MISPLACED[0])
        text = text[:a] + FAQ_MISPLACED[1] + text[b:]
    return text


def fetch(row: dict) -> Path:
    path = RAW / row["file"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(row["url"], headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=90) as response:
            path.write_bytes(response.read())
    return path


# ---------------------------------------------------------------------------------------------
# From text to sections


def mark(words: str) -> str:
    """How sections.csv names a place in a document without quoting it: the length of the words
    there, and a short hash of them."""
    return f"{len(words)}:{fingerprint(words)[:12]}"


def locate(text: str, marker: str, begin: int = 0) -> tuple[int, int]:
    """Where the words behind a marker stand first. Every place is tried, because some PDFs leave
    out the space before a word."""
    size = int(marker.partition(":")[0])
    for a in range(begin, len(text) - size + 1):
        if mark(text[a : a + size]) == marker:
            return a, a + size
    raise ValueError(f"not found: {marker}")


def cut(text: str, start: str, end: str) -> str:
    """The text from the first words of a section to its last words, both included."""
    a, _ = locate(text, start)
    _, b = locate(text, end, a)
    return text[a:b]


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def build(index: str = "public") -> list[dict]:
    """Every section with its text. Raises ValueError if a document no longer says the same.

    For the public index, a section that we may not publish has no text and no Hindi.
    """
    texts, chunks = {}, []
    documents, hindi, allowed = sources(), summaries(index), public_sources()
    for row in sections():
        key, name, text = row["source"], f"{row['scheme']}, {row['section']}", ""
        if index == "private" or key in allowed:
            if key not in texts:
                texts[key] = document_text(key, fetch(documents[key]))
            text = cut(texts[key], row["start"], row["end"])
            if row["sha256"] and fingerprint(text) != row["sha256"]:
                raise ValueError(f"{name}: the source has changed")
        chunks.append(
            {
                "id": name,
                "scheme": row["scheme"],
                "section": row["section"],
                "title": row["title"],
                "title_hi": row["title_hi"],
                "note": row["note"],
                "hindi": hindi[name] if text else "",
                "text": text,
                "source": documents[key]["title"],
                "document": key,
                "url": documents[key]["link"],
                "date": documents[key]["date"],
            }
        )
    return chunks


def save(chunks: list[dict], path: Path) -> None:
    lines = [json.dumps(chunk, ensure_ascii=False) for chunk in chunks]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load(index: str | None = None, path: Path | None = None) -> list[dict]:
    """The sections of one index. Without a name, KISAN_INDEX decides, and otherwise "public"."""
    index = index or os.getenv("KISAN_INDEX") or "public"
    if index not in CHUNKS:
        raise ValueError(f"unknown index {index!r}, expected one of {tuple(CHUNKS)}")
    path = path or CHUNKS[index]
    if not path.exists():
        save(build(index), path)
    chunks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return chunks if index == "private" else publishable(chunks) + pointers(chunks)


def publishable(chunks: list[dict]) -> list[dict]:
    """Only what we may publish. A section that doesn't say where it is from is left out."""
    allowed = public_sources()
    return [chunk for chunk in chunks if chunk.get("document") in allowed]


def pointers(chunks: list[dict]) -> list[dict]:
    """For each section that we may not publish: our own title for it and the website, no text.

    Without them the search finds the next best section, and the language model answers a question
    about the instalments from a section about the payment status. With them it finds the pointer,
    and the farmer gets the address of the website.
    """
    allowed = {chunk["id"] for chunk in publishable(chunks)}
    kept = ("id", "scheme", "section", "title", "title_hi")
    return [
        {key: chunk[key] for key in kept}
        | {"note": "", "hindi": "", "text": "", "url": SITES[chunk["scheme"]], "withheld": True}
        for chunk in chunks
        if chunk["id"] not in allowed and chunk.get("document")
    ]


def passage(chunk: dict) -> str:
    """What the search reads: our titles, our note, our Hindi and the official text."""
    head = f"{chunk['scheme']} ({SCHEMES[chunk['scheme']]}): {chunk['title']}. {chunk['title_hi']}"
    return "\n".join(part for part in (head, chunk["note"], chunk["hindi"], chunk["text"]) if part)


# ---------------------------------------------------------------------------------------------
# Checking the sections against the documents a second time


def second_reading(path: Path, page: int) -> str:
    """A page and the next one through another program (pdfminer), which shares no code with
    the first."""
    from pdfminer.high_level import extract_text

    return extract_text(str(path), page_numbers=[page, page + 1])


def letters(text: str) -> str:
    """Letters and digits only: the two programs don't agree on where a space is."""
    text = unicodedata.normalize("NFKC", tidy(text)).lower()  # "ﬁ" is one letter in some PDFs
    return re.sub(r"[^a-z0-9]", "", text)


def agreement(section: str, document: str, size: int = 12) -> float:
    """The share of a section's runs of 12 letters that the other reading has too."""
    section, document = letters(section), letters(document)
    runs = [section[i : i + size] for i in range(max(1, len(section) - size + 1))]
    return sum(run in document for run in runs) / len(runs)


def verify(chunks: list[dict]) -> list[tuple[str, float]]:
    """Read each PDF section a second time. Web pages have no second reading: we read them."""
    import pypdfium2

    documents, pages, result = sources(), {}, []
    for row, chunk in zip(sections(), chunks, strict=True):
        path = RAW / documents[row["source"]]["file"]
        if path.suffix != ".pdf" or not chunk["text"]:
            continue
        if path not in pages:
            pages[path] = [
                letters(page.get_textpage().get_text_range())
                for page in pypdfium2.PdfDocument(str(path))
            ]
        start = letters(chunk["text"][: int(row["start"].partition(":")[0])])
        # An index at the front repeats some headings, so take the page that fits best.
        found = [i for i, page in enumerate(pages[path]) if start in page] or [0]
        page = max(found, key=lambda i: agreement(chunk["text"], "".join(pages[path][i : i + 2])))
        result.append((chunk["id"], agreement(chunk["text"], second_reading(path, page))))
    return result


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    index = "private" if "--private" in sys.argv else "public"
    chunks = build(index)
    save(chunks, CHUNKS[index])
    for scheme in SCHEMES:
        total = sum(c["scheme"] == scheme for c in chunks)
        public = sum(c["scheme"] == scheme for c in publishable(chunks))
        print(f"{scheme}: {total} sections, {public} of them public")
    if "--verify" in sys.argv:
        for name, share in verify(chunks):
            print(f"{share:5.0%}  {name}")


if __name__ == "__main__":
    main()
