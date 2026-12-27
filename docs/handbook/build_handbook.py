"""Build the AI Journey Handbook with one command, from the repo root:

    python docs/handbook/build_handbook.py          # docs/AI_Journey_Handbook.pdf
    python docs/handbook/build_handbook.py png      # also one PNG per page in samples/ (git-ignored)

Needs the packages in docs/handbook/requirements.txt and an installed Edge or Chrome.
While pages are still missing, the PDF and the number list also go to samples/.
The build fails if text is cut off, overlapping, outside the page or smaller than 22 px, or if a
number on a page cannot be found in the files that the page names as its source (see audit.py).
"""

import importlib
import re
import sys
from pathlib import Path

from audit import check_numbers
from components import PLAN
from playwright.sync_api import sync_playwright
from render import AUDIT, document, launch, stylesheet

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

WIDTH, HEIGHT, MIN_FONT = 1080, 1350, 22
NAME, LEDGER = "AI_Journey_Handbook.pdf", "number_sources.csv"
PARTS = ("part_a", "foundations", "raj", "bhavesh", "capstone", "closing")

# On top of the audit in render.py: the side margins, the link box and the space between blocks.
MARGINS = """
() => [...document.querySelectorAll('.page')].flatMap(page => {
  const P = page.getBoundingClientRect(), live = page.querySelector('.live'), bad = [];
  const say = (what, e) => bad.push(`${page.id}: ${what}: "${e.textContent.trim().slice(0, 40)}"`);
  page.querySelectorAll('.hero span, p, h1, h2, table, text, math, foreignObject').forEach(e => {
    const r = e.getBoundingClientRect();
    if (r.width && (r.left < P.left + 70 || r.right > P.right - 70)) say('crosses the margin', e);
    if (live && !live.contains(e) && r.bottom > live.getBoundingClientRect().top - 8) say('runs into the link box', e);
  });
  const foot = page.querySelector('.foot');
  if (foot && foot.getBoundingClientRect().height > 48) say('footer on two lines', foot);
  const stack = page.querySelector('.stack');
  if (stack) {
    const blocks = [...stack.children].map(b => b.getBoundingClientRect());
    const used = blocks.reduce((sum, b) => sum + b.height, 20);
    const gap = (stack.clientHeight - used) / (blocks.length - 1);
    if (gap < 12) say(`blocks too close (${gap.toFixed(0)} px)`, stack);
    if (gap > 76) say(`page too empty (${gap.toFixed(0)} px gaps)`, stack);
  }
  return bad;
})
"""

# Words of running text per page: headings, paragraphs and captions, without tables and diagrams.
PROSE = """
() => [...document.querySelectorAll('.page')].map(page => [...page.querySelectorAll('h1, h2, p')]
  .filter(e => !e.closest('table, svg')).map(e => e.innerText).join(' ').split(/\\s+/).filter(Boolean).length)
"""


def collect():
    """Pages in the order of PLAN. A part whose file is not there yet is simply left out."""
    pages = {}
    for name in PARTS:
        if (HERE / f"{name}.py").exists():
            pages.update(importlib.import_module(name).PAGES)
    return {key: pages[key]() for key in PLAN if key in pages}


def save_pngs(tab, keys):
    out = HERE / "samples"
    out.mkdir(exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()
    for i, key in enumerate(keys):
        tab.locator(".page").nth(i).screenshot(path=out / f"{PLAN.index(key) + 1:02d}_{key}.png")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pages = collect()
    keys = list(pages)
    draft = len(pages) < len(PLAN)
    (HERE / "samples").mkdir(exist_ok=True)
    pdf = (HERE / "samples" if draft else ROOT / "docs") / NAME
    ledger = (HERE / "samples" if draft else HERE) / LEDGER
    html = document(
        "AI Journey Handbook", "\n".join(pages.values()), stylesheet(), f"{WIDTH}px {HEIGHT}px"
    )
    with sync_playwright() as playwright:
        browser = launch(playwright)
        tab = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT})
        tab.set_content(html)
        tab.evaluate("document.fonts.ready")
        # That audit counts pages; name them instead.
        found = [
            p for p in tab.evaluate(AUDIT, MIN_FONT) if 'overlaps "^"' not in p
        ]  # a hat on a letter is fine
        problems = [re.sub(r"^page (\d+)", lambda m: keys[int(m[1]) - 1], p) for p in found]
        problems += tab.evaluate(MARGINS)
        words = dict(zip(keys, tab.evaluate(PROSE), strict=True))
        if "png" in sys.argv:
            save_pngs(tab, keys)
        size = {"width": f"{WIDTH}px", "height": f"{HEIGHT}px", "prefer_css_page_size": True}
        tab.pdf(path=pdf, print_background=True, tagged=True, outline=True, **size)
        problems += check_numbers(tab, pdf, keys, ledger)
        browser.close()
    print("running words per page:", ", ".join(f"{k} {n}" for k, n in words.items()))
    print(
        f"{pdf.relative_to(ROOT).as_posix()}: {len(pages)} pages, {pdf.stat().st_size / 1e6:.1f} MB"
    )
    print(f"{len(problems)} problems", *problems, sep="\n  ")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
