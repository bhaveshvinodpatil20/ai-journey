"""The number audit: every number in the PDF must trace to a file that its page names as a source.

For each page it reads the numbers from the HTML, opens the files named in the page's footer (and,
on the sources page, in its table) and looks for each number there. It writes the result to
number_sources.csv, one row per number, and then checks that the PDF text holds no other number.

Numbers that are not results carry a `data-n` mark in the HTML: "made-up" (teaching examples),
"axis" (ticks), "label" (page, figure and module numbers) and "cite" (years of papers).
A one-digit match proves little, so these were also read against the module README by hand.
"""

import csv
import json
import re
from functools import cache
from pathlib import Path

import pypdfium2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

NUMBER = re.compile(r"(?<![\w.,])[-−+]?\d+(?:,\d{3})*(?:\.\d+)?%?")
FILE = re.compile(r"[\w./-]+\.(?:md|json|csv|ipynb|yml|py)")

# Text of every page, block by block, with the kind of each piece of text.
READ = """
() => [...document.querySelectorAll('.page')].map(page => {
  const blocks = new Map(), walk = document.createTreeWalker(page, NodeFilter.SHOW_TEXT);
  while (walk.nextNode()) {
    const node = walk.currentNode, el = node.parentElement;
    if (!node.data.trim()) continue;
    const block = el.closest('td, th, h1, h2, p, text, .foot, .run, .toc a, .node, .hero span, .count, math, .qa, div');
    const kind = el.closest('[data-n]')?.dataset.n || '';
    if (!blocks.has(block)) blocks.set(block, []);
    blocks.get(block).push([kind, node.data]);
  }
  return { foot: page.querySelector('.foot')?.textContent || 'README.md', files: [...page.querySelectorAll('[data-file]')].map(e => e.dataset.file),
           blocks: [...blocks.values()] };
})
"""


WORDS = "one two three four five six seven eight nine ten".split()


def numbers_in(words):
    """The numbers of a line, as digits. 'Eight small products' also counts as 8."""
    found = re.findall(r"(?<![\d.])\d+(?:,\d{3})*(?:\.\d+)?", words)
    return [plain(n) for n in found] + [
        str(WORDS.index(w) + 1) for w in re.findall(r"[a-z]+", words.lower()) if w in WORDS
    ]


def plain(number):
    """'−15.8%' -> '15.8', '189,856' -> '189856'."""
    return re.sub(r"[-−+,%]", "", number)


def walk_json(value, path=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from walk_json(item, f"{path}/{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from walk_json(item, f"{path}/{i}")
    elif isinstance(value, int | float) and not isinstance(value, bool):
        yield path, float(value)


@cache
def source_lines(path):
    """(place, text) pairs of one file. A notebook gives its sources and its saved outputs."""
    raw = (ROOT / path).read_text(encoding="utf-8")
    if path.endswith(".ipynb"):
        pieces = []
        for i, cell in enumerate(json.loads(raw)["cells"]):
            outputs = [
                "".join(o.get("text", "") or o.get("data", {}).get("text/plain", ""))
                for o in cell.get("outputs", [])
            ]
            for words in ("".join(cell["source"]), *outputs):
                pieces += [(f"cell {i}", w) for w in words.splitlines()]
        return pieces
    return [(f"line {i}", words) for i, words in enumerate(raw.splitlines(), 1)]


def find(number, context, files):
    """The best place for a number: the line that shares the most words with its sentence."""
    digits, best = plain(number), None
    wanted = set(re.findall(r"[a-z]{3,}", context.lower()))
    places = len(digits.partition(".")[2])
    for path in files:
        if path.endswith(".json"):
            scale = 100 if number.endswith("%") else 1
            for place, value in walk_json(json.loads((ROOT / path).read_text(encoding="utf-8"))):
                if f"{abs(value) * scale:.{places}f}" == digits:
                    score = 1 + len(wanted & set(re.findall(r"[a-z]{3,}", place.lower())))
                    if best is None or score > best[0]:
                        best = (score, path, place)
            continue
        for place, words in source_lines(path):
            if digits in numbers_in(words):
                score = (
                    2
                    + len(wanted & set(re.findall(r"[a-z]{3,}", words.lower())))
                    + (number in words)
                )
                if best is None or score > best[0]:
                    best = (score, path, place)
    return best and best[1:]


def named_files(text):
    """Paths in a footer. A path without its module folder belongs to the module named before it."""
    files, folder = [], ""
    for name in FILE.findall(text):
        path = name if (ROOT / name).is_file() else f"{folder}/{name}"
        if (ROOT / path).is_file():
            files.append(path)
            folder = path.split("/")[0]
    return files


def check_numbers(tab, pdf, keys, ledger):
    rows, problems = [], []
    for key, page in zip(keys, tab.evaluate(READ), strict=True):
        files = named_files(page["foot"]) + named_files(" ".join(page["files"]))
        for block in page["blocks"]:
            context = re.sub(r"\s+", " ", "".join(words for _, words in block)).strip()
            for kind, words in block:
                for number in NUMBER.findall(words):
                    if kind:
                        rows.append((key, number, kind, "", "", context[:90]))
                        continue
                    place = find(number, context, files)
                    if place is None:
                        problems.append(
                            f"{key}: {number} is not in {', '.join(files) or 'any named file'}: {context[:80]}"
                        )
                    rows.append(
                        (
                            key,
                            number,
                            "result" if place else "MISSING",
                            *(place or ("", "")),
                            context[:90],
                        )
                    )
    with ledger.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("page", "number", "kind", "file", "place", "text"))
        writer.writerows(rows)

    known = {}
    for key, number, *_ in rows:
        known.setdefault(key, set()).add(plain(number))
    document, seen = pypdfium2.PdfDocument(pdf), 0
    for key, sheet in zip(keys, document, strict=True):
        words = sheet.get_textpage().get_text_range()
        for number in NUMBER.findall(words):
            seen += 1
            if plain(number) not in known.get(key, set()):
                problems.append(
                    f"{key}: the PDF shows {number}, which is not in number_sources.csv"
                )
    document.close()
    kinds = [row[2] for row in rows]
    counts = ", ".join(f"{kinds.count(k)} {k}" for k in sorted(set(kinds)))
    print(f"number audit: {seen} numbers in the PDF text; ledger: {counts}")
    return problems
