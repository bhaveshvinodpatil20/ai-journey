"""The Constitution of India: the Hub copy, the official text, the check between them, the chunks.

The Hub copy, GSMS-B/constitution-of-india-json, gives us the list of Articles and their Part. The
text we trust is the official PDF of the Legislative Department. Run `python -m src.constitution` to
download both, compare every Article, and write:

- data/check.csv: one row per Article, with how far the Hub copy differs from the official text
- data/raw/articles.jsonl: every Article in the official wording, with its amendment notes
- data/raw/chunks.jsonl: the pieces we search, one per Article or per group of clauses
"""

import hashlib
import json
import re
import unicodedata
import urllib.request
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data"
RAW = DATA / "raw"

HUB_REPO = "GSMS-B/constitution-of-india-json"
HUB_REVISION = "89ddd020826d61f5036350c621cdc024d425bef2"  # the version we checked, 2026-10-15
OFFICIAL_URL = (
    "https://www.legislative.gov.in/static/uploads/2025/07/95ef471035ee0b5e4e5b1cac3d3584c1.pdf"
)
OFFICIAL_SHA256 = "c2e0f5f7a670d362038190d6792a688a37c25b3918b62f924cb7fe7444ae2608"
OFFICIAL_EDITION = "As on 10th September, 2026"  # printed on the cover
LAST_AMENDMENT = "the Constitution (One Hundred and Sixth Amendment) Act, 2023"  # in the preface
PREAMBLE_PAGE = 32  # 1-based page numbers in the official PDF
ARTICLE_PAGES = (33, 283)  # from Article 1 to Article 395

# Printed only as part of a whole Part that was omitted, not as an Article of its own.
NOT_PRINTED = {
    "238": "Omitted by the Constitution (Seventh Amendment) Act, 1956, s. 29 and Sch. "
    "(w.e.f. 1-11-1956), with the whole of Part VII, The States in Part B of the First Schedule.",
}

MARK = re.compile(r"⟨([^⟩]*)⟩")  # a footnote mark, as we write it: ⟨2⟩ or ⟨*⟩
# A footnote starts "1. Ins. by", "1.Ins. by", "1 Subs. by" or with a star.
NOTE_START = re.compile(
    r"^(?:(\d{1,2})(?:\.\s*|\s+(?=(?:Ins|Subs|Omitted|Rep|The|Added|Renumbered|See|Cl|Art|Sub)\b))"
    r"|⟨(\*+)⟩|(\*+)\s)"
)
HEADER = re.compile(r"CONSTITUTION OF INDIA|^\((Part|PART|Sch)")


# ---------------------------------------------------------------------------------------------
# Downloads


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download() -> tuple[Path, Path]:
    """Fetch the Hub copy and the official PDF into data/raw, and check the PDF's checksum."""
    from huggingface_hub import hf_hub_download

    hub = hf_hub_download(
        HUB_REPO,
        "articles.jsonl",
        repo_type="dataset",
        revision=HUB_REVISION,
        local_dir=RAW / "hub",
    )
    pdf = RAW / "official" / "coi_2026_english.pdf"
    if not pdf.exists():
        pdf.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(OFFICIAL_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            pdf.write_bytes(response.read())
    if sha256(pdf) != OFFICIAL_SHA256:
        raise ValueError(f"{pdf} is not the edition we checked: the checksum differs")
    return Path(hub), pdf


def load_hub(path: Path | None = None) -> list[dict]:
    path = path or RAW / "hub" / "articles.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# ---------------------------------------------------------------------------------------------
# Reading the official PDF


@dataclass
class Row:
    """One printed line: `kind` is body, heading or note. Footnote marks are written as ⟨n⟩."""

    page: int
    kind: str
    text: str


def _plain(text: str) -> str:
    """Symbol-font asterisks come out as private-use characters: turn them into '*'."""
    text = "".join("*" if 0xE000 <= ord(c) <= 0xF8FF else c for c in text)
    text = text.replace("––", "—").replace("--", "—")  # a few titles end in two short dashes
    return unicodedata.normalize("NFKC", text).replace("\u00a0", " ")


def _visible(page):
    """Drop text that a white box drawn later covers up.

    Some footnotes were corrected by painting a white box over the old words, "(date yet to be
    notified)", and printing the new ones on top. Both are still in the file. The old words come
    before the box in the drawing order, so a character inside a white box drawn after it is hidden.
    """
    hidden = set()
    chars = 0
    covering = []
    for obj in page.layout._objs:  # in drawing order
        kind = type(obj).__name__
        if kind == "LTChar":
            chars += 1
        elif kind == "LTRect" and obj.fill and obj.non_stroking_color in ((1,), (1, 1, 1), 1):
            covering.append((chars, obj.bbox))
    if not covering:
        # The Hub's copy of the May edition has a large grey "IndiaCode" stamp on every page.
        return page.filter(lambda o: o.get("object_type") != "char" or o["size"] < 25)
    layout_chars = [o for o in page.layout._objs if type(o).__name__ == "LTChar"]
    for drawn_before, (x0, y0, x1, y1) in covering:
        for i, c in enumerate(layout_chars[:drawn_before]):
            cx = (c.x0 + c.x1) / 2
            cy = (c.y0 + c.y1) / 2
            if x0 - 1 <= cx <= x1 + 1 and y0 - 1 <= cy <= y1 + 1:
                hidden.add(i)
    keep = {
        (round(c["x0"], 2), round(c["top"], 2), c["text"])
        for i, c in enumerate(page.chars)
        if i not in hidden
    }
    return page.filter(
        lambda o: (
            o.get("object_type") != "char"
            or (round(o["x0"], 2), round(o["top"], 2), o["text"]) in keep
        )
    )


def page_rows(page, number: int) -> list[Row]:
    """Split one PDF page into rows of body text, headings and footnotes, using the font sizes.

    Superscript footnote marks are much smaller than the body, and the footnotes at the bottom a
    little smaller.
    """
    page = _visible(page)
    words = page.extract_words(extra_attrs=["size", "fontname"], x_tolerance=1.5, y_tolerance=2)
    for w in words:
        w["text"] = _plain(w["text"])
    words = [w for w in words if w["text"].strip()]
    if not words:
        return []
    # The body is the largest common size. Not simply the most common: on a page with long
    # footnotes, the footnote size can win.
    sizes = Counter()
    for w in words:
        if w["bottom"] >= 108:  # not the running header
            sizes[round(w["size"], 1)] += len(w["text"])
    most = max(sizes.values())
    body = max(size for size, count in sizes.items() if count >= 0.3 * most)
    small = [w for w in words if w["size"] < 0.75 * body]
    normal = [w for w in words if w["size"] >= 0.75 * body]

    # Group the normal words into lines by their baseline.
    lines: list[list[dict]] = []
    for w in sorted(normal, key=lambda w: w["bottom"]):
        if lines and abs(w["bottom"] - lines[-1][0]["bottom"]) <= 3:
            lines[-1].append(w)
        else:
            lines.append([w])
    # A superscript sits a few points above the line it belongs to.
    for w in small:
        below = [line for line in lines if 0 <= line[0]["bottom"] - w["bottom"] <= 11]
        if below:
            below[0].append(dict(w, mark=True))

    left = min(w["x0"] for w in normal)
    right = max(w["x1"] for w in normal)
    centre = (left + right) / 2
    rows: list[Row] = []
    in_notes = False
    after_part = False
    for line in lines:
        line.sort(key=lambda w: w["x0"])
        text = ""
        previous = None
        for w in line:
            t = w["text"]
            if w.get("mark") and (t.isdigit() or set(t) == {"*"}) and len(t) <= 3:
                t = f"⟨{t}⟩"
            # pdfplumber splits a word where the font changes, as in "etc.—": keep those together.
            touching = previous is not None and w["x0"] - previous["x1"] < 1.0
            if text and not touching and not text.endswith("⟩"):
                text += " "
            text += t
            previous = w
        bottom = line[0]["bottom"]
        plain = [w for w in line if not w.get("mark")]
        size = sum(w["size"] * len(w["text"]) for w in plain) / max(
            1, sum(len(w["text"]) for w in plain)
        )
        if bottom < 108 and HEADER.search(text):
            continue  # the running header
        if bottom > page.height - 40 and text.strip().isdigit():
            continue  # the page number at the foot
        if not in_notes and size < 0.91 * body and NOTE_START.match(text):
            in_notes = True
        if in_notes:
            rows.append(Row(number, "note", text))
            continue
        styled = all(("Italic" in w["fontname"] or "Bold" in w["fontname"]) for w in plain)
        x0, x1 = line[0]["x0"], line[-1]["x1"]
        centred = abs((x0 + x1) / 2 - centre) < 10 and x0 - left > 25
        looks_like_heading = (
            re.match(r"^(?:⟨[^⟩]*⟩)*(PART|CHAPTER)\s+[IVXLC]+", text)
            or (after_part and centred)  # the Part's name, under "PART VII"
            or (styled and centred and not re.search(r"[;:,.—-]$", text))
            or (text.isupper() and len(text) > 3 and not re.match(r"^\(?[ivxlc]+\)", text))
        )
        after_part = bool(re.match(r"^(?:⟨[^⟩]*⟩)*PART\s+[IVXLC]+", text))
        rows.append(Row(number, "heading" if looks_like_heading else "body", text))
    return rows


def read_pdf(pdf_path: Path, first: int, last: int) -> list[Row]:
    import pdfplumber

    with pdfplumber.open(pdf_path) as pdf:
        rows = []
        for number in range(first, last + 1):
            rows += page_rows(pdf.pages[number - 1], number)
    return rows


def page_notes(rows: list[Row]) -> dict[tuple[int, str], str]:
    """The footnotes of each page, keyed by (page, mark). Starred notes get the keys *1, *2..."""
    notes: dict[tuple[int, str], str] = {}
    last_key = None
    stars: Counter = Counter()
    for row in rows:
        if row.kind != "note":
            continue
        m = NOTE_START.match(row.text)
        if m and m.group(1):
            last_key = (row.page, m.group(1))
            notes[last_key] = row.text[m.end() :].strip()
        elif m:
            stars[row.page] += 1
            last_key = (row.page, f"*{stars[row.page]}")
            notes[last_key] = row.text[m.end() :].strip()
        elif last_key:
            notes[last_key] += " " + row.text.strip()  # the note goes on, even onto the next page
    return {k: re.sub(r"\s+", " ", v).strip() for k, v in notes.items()}


def _number_pattern(number: str) -> str:
    """'243-I' is printed as '243I' in places, so make the hyphen optional."""
    return re.escape(number).replace(r"\-", "-?")


def _first_word(title: str) -> str:
    words = re.findall(r"[A-Za-z]+", title)
    return words[0].lower() if words else ""


def split_articles(rows: list[Row], hub: list[dict]) -> list[dict]:
    """Cut the official text into Articles, using the Hub's list of Article numbers as anchors."""
    body = [r for r in rows if r.kind != "note"]
    starts: list[int | None] = []
    pointer = 0
    for article in hub:
        pattern = re.compile(
            r"^(?:⟨[^⟩]*⟩|\*)*\s*\[?\s*" + _number_pattern(article["article_number"]) + r"\s*\.\s*"
        )
        found = None
        for i in range(pointer, len(body)):
            r = body[i]
            m = pattern.match(r.text)
            if r.kind == "body" and m:
                rest = r.text[m.end() :]
                word = _first_word(rest.lstrip("[").lstrip("⟨*⟩"))
                hub_word = _first_word(article["article_title"])
                if word and (word == hub_word or hub_word == "omitted"):
                    found = i
                    break
        starts.append(found)
        if found is not None:
            pointer = found + 1

    articles = []
    known = [s for s in starts if s is not None]
    for article, start in zip(hub, starts, strict=True):
        if start is None:
            number = article["article_number"]
            if number in NOT_PRINTED:
                text = NOT_PRINTED[number]
                articles.append(
                    {
                        "article_number": number,
                        "title_official": "",
                        "text_marked": text,
                        "pages": [],
                        "marks": [],
                        "printed": False,
                    }
                )
            else:
                articles.append({"article_number": number, "missing": True})
            continue
        later = [s for s in known if s > start]
        end = later[0] if later else len(body)
        piece = body[start:end]
        lines = [r.text for r in piece if r.kind == "body"]
        text = _join_lines(lines)
        # The title ends at the first dash: "21. Protection of life and personal liberty.—No
        # person". One title ends in ".-" instead.
        dash = re.search(r"—|\.-(?=\s|\()", text)
        head, rest = (text[: dash.start()], text[dash.end() :]) if dash else (text, "")
        title = re.sub(r"^(?:⟨[^⟩]*⟩)*\s*\[?\s*[0-9A-Z-]+\s*\.\s*", "", head).strip()
        # A mark on the headings just above the Article belongs to it: "PART IVA" carries the note
        # that the 42nd Amendment inserted the fundamental duties.
        above = start
        while above > 0 and body[above - 1].kind == "heading":
            above -= 1
        marked = [r for r in body[above:start] if r.kind == "heading"]
        marked += [r for r in piece if r.kind == "body"]
        marks = {(r.page, m) for r in marked for m in MARK.findall(r.text)}
        articles.append(
            {
                "article_number": article["article_number"],
                "title_official": title.strip(" []."),
                "text_marked": rest.strip(),
                "pages": sorted({r.page for r in piece}),
                "marks": sorted(marks),
            }
        )
    return articles


def _join_lines(lines: list[str]) -> str:
    """Join printed lines into one string.

    A line that ends in a hyphen goes on without a space: this PDF never breaks a word across lines,
    so the hyphen belongs to the word, as in "Fifty-\nseventh".
    """
    text = ""
    for line in lines:
        line = line.strip()
        if text.endswith("-") and not text.endswith(" -"):
            text += line
        else:
            text = f"{text} {line}" if text else line
    return re.sub(r"\s+", " ", text).strip()


def attach_notes(articles: list[dict], notes: dict[tuple[int, str], str]) -> None:
    """Give every Article the footnotes its marks point to, in order and without repeats."""
    for a in articles:
        if a.get("missing"):
            continue
        found = []
        for page, mark in a.pop("marks"):
            if mark.startswith("*"):
                keys = sorted(k for k in notes if k[0] == page and k[1].startswith("*"))
            else:
                keys = [(page, mark)]
            for key in keys:
                if key in notes and notes[key] not in found:
                    found.append(notes[key])
        a["notes"] = found


def clean(text: str) -> str:
    """The text as a reader wants it: no footnote marks and no amendment brackets."""
    text = MARK.sub("", text)
    text = text.replace("[", "").replace("]", "")
    text = re.sub(r"\*(\s*\*)+", "* * *", text)
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def read_preamble(pdf_path: Path) -> dict:
    rows = read_pdf(pdf_path, PREAMBLE_PAGE, PREAMBLE_PAGE)
    # Its last line is in capitals, so keep the headings too, except the title of the page.
    lines = [
        r.text
        for r in rows
        if r.kind != "note"
        and r.text.replace(" ", "") not in ("PREAMBLE", "THECONSTITUTIONOFINDIA")
    ]
    text = _join_lines(lines)
    notes = page_notes(rows)
    marks = {(PREAMBLE_PAGE, m) for m in MARK.findall(text)}
    return {
        "article_number": "Preamble",
        "title_official": "Preamble",
        "text_marked": text,
        "pages": [PREAMBLE_PAGE],
        "notes": [notes[k] for k in sorted(marks) if k in notes],
    }


# ---------------------------------------------------------------------------------------------
# Comparing the Hub copy with the official text


def normalise(text: str) -> str:
    """Only the words: no footnote marks or numbers, brackets, asterisks, quotes or punctuation."""
    t = MARK.sub(" ", text.lower())
    t = re.sub(r"\d+\s*(?=[\[*])", " ", t)  # the Hub writes marks as plain digits: 2[ or 1***
    t = re.sub(r"[\[\]*“”\"'‘’]", " ", t)
    t = re.sub(r"[—–-]", " ", t)
    t = re.sub(r"[^\w\s]", " ", t)
    return " ".join(t.split())


def diff(hub_text: str, official_text: str) -> tuple[float, str, str]:
    """How alike two texts are (1.0 = the same words), and what only each one has."""
    a, b = normalise(hub_text).split(), normalise(official_text).split()
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    only_hub, only_official = [], []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "delete"):
            only_hub.append(" ".join(a[i1:i2]))
        if tag in ("replace", "insert"):
            only_official.append(" ".join(b[j1:j2]))
    return matcher.ratio(), " | ".join(only_hub), " | ".join(only_official)


# Found by reading the Hub's own PDF, the edition of 1 May 2026, with the same code: these are the
# only Articles whose words changed by September. Everything else differed only in spacing.
EDITION_CHANGES = {
    "31A": "September 2026 edition: Kerala is now Keralam (Kerala (Alteration of Name) Act, 2026)",
    "290A": "September 2026 edition: Kerala is now Keralam (Kerala (Alteration of Name) Act, 2026)",
}


def verdict(article: str, hub_text: str, official_text: str) -> str:
    """Name what is wrong with the Hub's text of one Article. The official text is always kept."""
    score, only_hub, only_official = diff(hub_text, official_text)
    if score == 1.0:
        return "same"
    if article in EDITION_CHANGES:
        return EDITION_CHANGES[article]
    if hub_text.strip().rstrip(".") == "Omitted":
        return "Hub copy: says only 'Omitted', not by which amendment"
    if normalise(hub_text).replace(" ", "") == normalise(official_text).replace(" ", ""):
        return "Hub copy: words run together or split"
    extra = only_hub.replace("|", " ").split()
    missing = only_official.replace("|", " ").split()
    if extra and all(w.isdigit() for w in extra) and len(missing) < 3:
        return "Hub copy: stray footnote numbers"
    if len(missing) >= 5 and len(extra) < 5:
        return "Hub copy: words or clauses missing"
    if len(extra) >= 5 and len(missing) < 5:
        return "Hub copy: footnote text or other words mixed in"
    if len(extra) >= 5 and len(missing) >= 5:
        return "Hub copy: words missing and others mixed in"
    return "Hub copy: a few words differ"


def check(hub: list[dict], official: list[dict]) -> list[dict]:
    rows = []
    for h, o in zip(hub, official, strict=True):
        if o.get("printed") is False:
            rows.append(
                {
                    "article": h["article_number"],
                    "title": h["article_title"],
                    "similarity": None,
                    "verdict": "not printed on its own: its whole Part is omitted",
                }
            )
            continue
        if o.get("missing"):
            rows.append(
                {
                    "article": h["article_number"],
                    "title": h["article_title"],
                    "similarity": None,
                    "verdict": "not found in the official PDF",
                }
            )
            continue
        score, only_hub, only_official = diff(h["text"], o["text_marked"])
        rows.append(
            {
                "article": h["article_number"],
                "title": h["article_title"],
                "similarity": round(score, 4),
                "verdict": verdict(h["article_number"], h["text"], o["text_marked"]),
                "only_in_hub": only_hub[:300],
                "only_in_official": only_official[:300],
            }
        )
    return rows


# ---------------------------------------------------------------------------------------------
# Chunks

MAX_CHARS = 1500  # e5-small reads at most 512 tokens; this keeps a chunk well inside that
CLAUSE = re.compile(r"(?<=[.:;—\]])\s+(?=(?:⟨[^⟩]*⟩)*\[?\(\d+[A-Z]*\)\s)")
SUB_CLAUSE = re.compile(r"(?<=[.:;—\]])\s+(?=(?:⟨[^⟩]*⟩)*\[?\([a-z]{1,2}\)\s)")


def split_clauses(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Cut an Article at its numbered clauses, (1), (2), (2A)... and a clause that is still too
    long at its sub-clauses, (a), (b)..."""
    pieces = []
    for clause in CLAUSE.split(text):
        if len(clean(clause)) > max_chars:
            pieces += SUB_CLAUSE.split(clause)
        else:
            pieces.append(clause)
    return [p.strip() for p in pieces if p.strip()]


def _clause_label(piece: str) -> str | None:
    m = re.match(r"^(?:⟨[^⟩]*⟩)*\[?\((\d+[A-Z]*)\)", piece)
    return m.group(1) if m else None


def make_chunks(article: dict, max_chars: int = MAX_CHARS) -> list[dict]:
    """One chunk for a short Article. A long one is cut at its clauses, packed up to max_chars."""
    marked = article["text_marked"]
    pieces = split_clauses(marked, max_chars) if len(clean(marked)) > max_chars else [marked]
    groups: list[list[str]] = []
    for piece in pieces:
        if groups and len(clean(" ".join(groups[-1] + [piece]))) <= max_chars:
            groups[-1].append(piece)
        else:
            groups.append([piece])
    chunks = []
    for i, group in enumerate(groups):
        labels = [label for label in map(_clause_label, group) if label]
        clauses = ""
        if len(groups) > 1 and labels:
            clauses = labels[0] if len(labels) == 1 else f"{labels[0]}-{labels[-1]}"
        chunk_id = article["article"] if len(groups) == 1 else f"{article['article']}#{i + 1}"
        chunks.append(
            {
                "chunk_id": chunk_id,
                "article": article["article"],
                "title": article["title"],
                "part": article["part"],
                "part_title": article["part_title"],
                "clauses": clauses,
                "text": clean(" ".join(group)),
                "notes": article["notes"],
            }
        )
    return chunks


def heading(chunk: dict) -> str:
    """The line in front of every chunk, so that it knows where it stands."""
    where = "Preamble" if chunk["article"] == "Preamble" else f"Article {chunk['article']}"
    clauses = f", clauses ({chunk['clauses']})" if chunk.get("clauses") else ""
    part = f" (Part {chunk['part']}: {chunk['part_title'].title()})" if chunk.get("part") else ""
    return f"{where}{clauses}. {chunk['title']}{part}."


def passage(chunk: dict, with_notes: bool = True) -> str:
    """The text we index and show to the model: heading, text and the amendment notes."""
    text = f"{heading(chunk)}\n{chunk['text']}"
    if with_notes and chunk.get("notes"):
        text += "\nAmendment notes: " + " ".join(chunk["notes"])
    return text


def load_chunks(path: Path | None = None) -> list[dict]:
    path = path or RAW / "chunks.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def title(hub_row: dict, official: dict) -> str:
    """The Hub's title, unless it only says "Omitted": then the one printed in the official text."""
    hub_title = hub_row.get("article_title", "Preamble")
    if hub_title.rstrip(".") == "Omitted" and official.get("title_official"):
        return official["title_official"]
    return hub_title


def build() -> dict:
    """Download, check and chunk. Returns counts for the README."""
    import csv

    hub_path, pdf = download()
    hub = load_hub(hub_path)
    rows = read_pdf(pdf, *ARTICLE_PAGES)
    official = split_articles(rows, hub)
    attach_notes(official, page_notes(rows))
    report = check(hub, official)
    with (DATA / "check.csv").open("w", encoding="utf-8", newline="") as f:
        fields = ["article", "title", "similarity", "verdict", "only_in_hub", "only_in_official"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report)

    articles = []
    preamble = read_preamble(pdf)
    for h, o in [({"article_number": "Preamble"}, preamble), *zip(hub, official, strict=True)]:
        if o.get("missing"):
            continue
        articles.append(
            {
                "article": h["article_number"],
                "title": title(h, o),
                "part": h.get("part_number", ""),
                "part_title": h.get("part_title", ""),
                "text_marked": o["text_marked"],
                "text": clean(o["text_marked"]),
                "notes": o["notes"],
                "pages": o["pages"],
            }
        )
    chunks = [c for a in articles for c in make_chunks(a)]
    write_jsonl(articles, RAW / "articles.jsonl")
    write_jsonl(chunks, RAW / "chunks.jsonl")
    return {
        "hub_articles": len(hub),
        "articles": len(articles),
        "chunks": len(chunks),
        "verdicts": Counter(r["verdict"] for r in report),
    }


if __name__ == "__main__":
    print(build())
