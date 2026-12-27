"""Fonts, the HTML document, the browser and the layout audit of the handbook."""

import base64
import sys
from pathlib import Path

from playwright.sync_api import Error

HERE = Path(__file__).resolve().parent

DEVANAGARI = "U+0900-097F, U+200C-200D, U+25CC, U+A8E0-A8FF"

# Runs in the browser. Returns a list of layout problems for every .page.
AUDIT = """
(minFont) => {
  const bad = [];
  document.querySelectorAll('.page').forEach((page, n) => {
    const P = page.getBoundingClientRect(), say = (m, t) => bad.push(`page ${n + 1}: ${m}: "${t.trim().slice(0, 50)}"`);
    const foot = page.querySelector('.foot');
    const items = [];
    const walk = document.createTreeWalker(page, NodeFilter.SHOW_TEXT);
    while (walk.nextNode()) {
      const node = walk.currentNode;
      if (!node.data.trim()) continue;
      const range = document.createRange(); range.selectNodeContents(node);
      const el = node.parentElement, svg = el.closest('svg');
      let scale = 1;
      if (svg && svg.getScreenCTM()) { const m = (el.ownerSVGElement ? el : el.closest('foreignObject')).getScreenCTM(); scale = Math.hypot(m.a, m.b); }
      const size = parseFloat(getComputedStyle(el).fontSize) * scale;
      if (size < minFont - 0.05) say(`text too small (${size.toFixed(1)}px)`, node.data);
      for (const r of range.getClientRects()) {
        if (r.width < 1) continue;
        const pad = r.height * 0.16;
        items.push({ t: node.data, l: r.left, r: r.right, a: r.top + pad, b: r.bottom - pad, foot: foot && foot.contains(el) });
        if (r.left < P.left + 8 || r.right > P.right - 8 || r.top < P.top || r.bottom > P.bottom) say('outside the page', node.data);
      }
    }
    const limit = foot ? foot.getBoundingClientRect().top : P.bottom;
    page.querySelectorAll('.fig, table').forEach(e => { if (e.getBoundingClientRect().bottom > limit - 4) say('box runs into the footer', e.textContent); });
    for (const i of items) if (!i.foot && i.b > limit) say('runs into the footer', i.t);
    for (let i = 0; i < items.length; i++) for (let j = i + 1; j < items.length; j++) {
      const A = items[i], B = items[j];
      if (Math.min(A.r, B.r) - Math.max(A.l, B.l) > 2 && Math.min(A.b, B.b) - Math.max(A.a, B.a) > 2) say('overlaps "' + B.t.trim().slice(0, 30) + '"', A.t);
    }
    page.querySelectorAll('.node').forEach(d => {
      const c = d.firstElementChild;
      if (c.offsetHeight > d.clientHeight - 4 || c.scrollWidth > d.clientWidth) say('box too small', d.textContent);
    });
  });
  return bad;
}
"""


def stylesheet():
    """The bundled fonts, embedded, and theme.css."""
    faces = ""
    for font in sorted((HERE / "fonts").glob("*.woff2")):
        family, weight = font.stem.split("-")
        data = base64.b64encode(font.read_bytes()).decode()
        family = {"Inter": "Inter", "NotoSansDevanagari": "Noto Sans Devanagari"}[family]
        weight = {"Inter400": "400", "Inter600": "600", "Inter800": "700 800"}.get(
            family + weight, "400" if weight == "400" else "600 800"
        )
        scope = f"unicode-range:{DEVANAGARI};" if "Devanagari" in family else ""
        faces += f'@font-face{{font-family:"{family}";font-weight:{weight};{scope}src:url(data:font/woff2;base64,{data}) format("woff2")}}\n'
    return faces + (HERE / "theme.css").read_text(encoding="utf-8")


def document(title, body, css, size):
    return (
        f'<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<title>{title}</title>\n'
        f"<style>\n{css}\n@page {{ size: {size}; margin: 0; }}\n</style>\n</head>\n<body>\n{body}\n</body>\n</html>\n"
    )


def launch(playwright):
    for channel in ("msedge", "chrome", None):
        try:
            return playwright.chromium.launch(channel=channel)
        except Error:
            continue
    sys.exit(
        "No browser found. Install Edge or Chrome, or run: python -m playwright install chromium"
    )
