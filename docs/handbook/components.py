"""Building blocks of the handbook: page frame, text blocks, equations, diagrams and charts.

Everything returns an HTML, MathML or SVG string. A number that is not a result carries a
`data-n` mark, so the number audit can tell them apart: "made-up" for teaching examples,
"axis" for axis ticks, "label" for names such as figure numbers, "cite" for years of papers.
"""

from html import escape
from pathlib import Path

import numpy as np
import quotes_bhavesh
import quotes_raj
from kit import PROJECTS, arrow, line, qr, short_url, svg, text, type_name

ROOT = Path(__file__).resolve().parents[2]
MODULES = list(PROJECTS)
APPS = MODULES[:-1]  # the capstone has its own chapter
CAPSTONE = ("brief", "architecture", "results", "incident", "next")

# Every page in order. Page numbers, the contents page and the cover come from here.
PLAN = [
    "cover",
    "glance",
    *(f"A{m}" for m in MODULES),
    "workflow",
    "contents",
    *(f"foundations-{i}" for i in range(1, 5)),
    *(f"{m}-{part}" for m in APPS for part in ("concept", "project", "results")),
    *(f"09-{part}" for part in CAPSTONE),
    "engineering-1",
    "engineering-2",
    "revision-1",
    "revision-2",
    "revision-3",
    "sources",
]


def number(key):
    return PLAN.index(key) + 1


def owner_line(module):
    baseline, challenger = PROJECTS[module][2:4]
    if not baseline:
        return "Built by Raj Patil and Bhavesh Patil, split by component"
    return f"Baseline by {baseline}, challenger by {challenger}"


# ---- Page frame and text blocks ----


def page(key, colour, left, right, blocks, source):
    """One page. The blocks share the free height evenly; the footer names the source files."""
    body = "".join(f"<div>{b}</div>" for b in blocks)
    return (
        f'<section class="page t-{colour}" id="{key}"><div class="strip"><i></i></div>'
        f'<div class="run" data-n="label"><span><b>{left}</b></span><span>{right}</span></div>'
        f'<div class="stack">{body}</div>'
        f'<div class="foot" data-n="label"><span>Source: {source}</span><span class="num">{number(key)}</span></div></section>'
    )


def files(words, *paths):
    """A short name for several files in a footer. The number audit reads the full paths."""
    return f'<span data-file="{" ".join(paths)}">{words}</span>'


def chapter(module, part, blocks, source):
    """One page of a project chapter: three for an app, five for the capstone."""
    parts = CAPSTONE if module == "09" else ("concept", "project", "results")
    name, colour, *_ = PROJECTS[module]
    left = f"Chapter {int(module)}: {type_name(colour)}"
    place = f"{name}, {parts.index(part) + 1} of {len(parts)}"
    return page(f"{module}-{part}", colour, left, place, blocks, source)


def title(heading, lead="", size=54):
    lead = f'<p class="intro">{lead}</p>' if lead else ""
    return f'<h1 style="font-size:{size}px">{heading}</h1>{lead}'


def hero(size, *values, spacing=-0.015, against=False):
    """One headline value, or two joined by a thin arrow or by "vs"."""
    w, h, stroke = size * 0.78, size * 0.6, max(4, size / 26)
    y, head = h / 2, h * 0.28
    d = f"M4 {y}H{w - 6}M{w - 6 - head} {y - head}L{w - 6} {y}L{w - 6 - head} {y + head}"
    arrow = f'<svg width="{w}" height="{h}" aria-label="to"><path d="{d}" fill="none" stroke="var(--navy)" stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    if against:
        arrow = f'<i style="font-size:{size * 0.34:.0f}px">vs</i>'
    return f'<div class="hero" style="font-size:{size}px;gap:{size * 0.22:.0f}px;letter-spacing:{spacing}em">{arrow.join(f"<span>{v}</span>" for v in values)}</div>'


def note(heading, html):
    return f'<div class="note"><h2>{heading}</h2><p>{html}</p></div>'


def plain(heading, html):
    return f"<h2>{heading}</h2><p>{html}</p>"


def quotes(module):
    """A short quote from each teach-back. The build stops if the words are not in the README."""
    readme = (ROOT / PROJECTS[module][5] / "README.md").read_text(encoding="utf-8")
    body = "<h2>From our teach-backs</h2>"
    for who, words in (
        ("Raj", quotes_raj.QUOTES[module]),
        ("Bhavesh", quotes_bhavesh.QUOTES[module]),
    ):
        part = readme.partition(f"### {who} explains")[2].partition("###")[0]
        if words not in " ".join(part.split()):
            raise ValueError(f"{module}: not in the teach-back of {who}: {words}")
        shown = words.replace("'", "’")
        topic = part.strip().splitlines()[0]
        body += f'<p class="quote">“{shown}”<br><span>{who}, on {topic}</span></p>'
    return body


def columns(left, right, widths="1fr 1fr", rule=False, align="start"):
    cls = "cols rule" if rule else "cols"
    return f'<div class="{cls}" style="grid-template-columns:{widths};align-items:{align}"><div>{left}</div><div>{right}</div></div>'


def caption(name, words):
    return f'<p class="cap"><b data-n="label">{name}.</b> {words}</p>'


def figure(name, drawing, words):
    return f'<div class="fig">{drawing}{caption(name, words)}</div>'


def table(name, words, header, rows, best=(), numeric=()):
    def cells(row, tag):
        return "".join(
            f'<{tag} class="{"n" if i in numeric else ""}">{c}</{tag}>' for i, c in enumerate(row)
        )

    body = "".join(
        f'<tr class="{"best" if i in best else ""}">{cells(r, "td")}</tr>'
        for i, r in enumerate(rows)
    )
    head = f"<tr>{cells(header, 'th')}</tr>" if header else ""
    return (
        f'<div class="tab">{caption(name, words) if name else ""}<table>{head}{body}</table></div>'
    )


def facts(rows):
    """A two-column table without a header: data source, size, licence."""
    body = "".join(f"<tr><td><b>{a}</b></td><td>{b}</td></tr>" for a, b in rows)
    return f'<div class="tab facts"><table>{body}</table></div>'


def live(module):
    url = PROJECTS[module][4]
    return (
        f'<a class="live" href="{url}">{qr(url)}<div><p>Try the demo</p><p class="u">{short_url(url)}</p>'
        f'<p class="by">{owner_line(module)}</p></div></a>'
    )


def live_line(module):
    """One line with the live link and the owner, for the project page of a chapter."""
    url = PROJECTS[module][4]
    return f'<p class="cap">Demo: <a href="{url}"><b data-n="label">{short_url(url)}</b></a><br>{owner_line(module)}</p>'


def overview(m, problem, value, headline, detail, drawing, words, how, source, room=26):
    """The page of a project in Part A. With less room, copying from the PDF splits the headline."""
    name, colour, *_ = PROJECTS[m]
    blocks = [
        f'<p class="kicker">{type_name(colour)}</p><h1 style="font-size:76px">{name}</h1><p class="lead">{problem}</p>',
        f'{value}<p class="sub" style="margin-top:{room}px"><b>{headline}</b><br>{detail}</p>',
        figure(f"Figure A{int(m) + 1}", drawing, words),
        note("How to read it", how),
        live(m),
    ]
    return page(f"A{m}", colour, "Part A: Overview", f"Project {m}", blocks, source)


# ---- Equations (MathML) ----


def mi(x):
    return f"<mi>{x}</mi>"


def mn(x):
    return f"<mn>{x}</mn>"


def mo(x, big=False):
    """An operator. Brackets stay as high as the text, unless they hold a sum or a fraction."""
    return f"<mo>{x}</mo>" if big or x not in "()" else f'<mo stretchy="false">{x}</mo>'


def group(*parts):
    return f"<mrow>{''.join(parts)}</mrow>"


def sub(a, b):
    return f"<msub>{a}{b}</msub>"


def sup(a, b):
    return f"<msup>{a}{b}</msup>"


def frac(a, b):
    return f'<mfrac displaystyle="true">{a}{b}</mfrac>'


def total(below, above=""):
    """A sum sign with limits."""
    space = '<mspace width=".16em"></mspace>'
    if above:
        return f"<munderover><mo>∑</mo>{below}{above}</munderover>{space}"
    return f"<munder><mo>∑</mo>{below}</munder>{space}"


def brackets(*parts):
    return f'<mo stretchy="false">(</mo>{"".join(parts)}<mo stretchy="false">)</mo>'


def equation(name, *parts, size=37):
    return f'<div class="eq" data-n="label"><math display="block" style="font-size:{size}px">{"".join(parts)}</math><span class="no">({name})</span></div>'


def var(x, below=""):
    inner = sub(mi(x), mi(below)) if below else mi(x)
    size = 1.36 if below else 1.2
    return f'<math style="font-size:{size}em;line-height:1" data-n="label">{inner}</math>'


# ---- Marks ----


def dot(x, y, r=5, fill="var(--c)", stroke="var(--cream)", width=1.5, extra=""):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" {extra}/>'


def ring(x, y, r=8):
    return dot(x, y, r, "var(--cream)", "var(--c)", 3)


def square(x, y, r=7, fill="var(--navy)"):
    return f'<rect x="{x - r:.1f}" y="{y - r:.1f}" width="{2 * r}" height="{2 * r}" fill="{fill}"/>'


def mark(kind, x, y, r=6, faded=False):
    """One point of group 0, 1 or 2: filled circle, open circle, navy triangle."""
    extra = 'opacity=".28"' if faded else ""
    if kind == 0:
        return dot(x, y, r, extra=extra)
    if kind == 1:
        return dot(x, y, r - 0.5, "var(--cream)", "var(--c)", 2.5, extra)
    return f'<path d="M{x:.1f} {y - r - 1:.1f}l{r + 1} {2 * r}h-{2 * r + 2}z" fill="var(--navy)" stroke="var(--cream)" stroke-width="1.5" {extra}/>'


def cross(x, y, r=10):
    """A cluster centre, with a cream outline so it reads on top of the points."""
    d = f"M{x - r:.1f} {y - r:.1f}L{x + r:.1f} {y + r:.1f}M{x - r:.1f} {y + r:.1f}L{x + r:.1f} {y - r:.1f}"
    return f'<path d="{d}" stroke="var(--cream)" stroke-width="10" stroke-linecap="round"/><path d="{d}" stroke="var(--navy)" stroke-width="4.5" stroke-linecap="round"/>'


def label(x, y, words, weight=400, anchor="start", fill="var(--navy)", kind="", halo=False):
    extra = f'data-n="{kind}"' if kind else ""
    words, back = str(words), ""
    if halo:  # a cream patch behind the text hides grid lines
        width = len(words) * 12.4 + 4
        left = x - {"start": 4, "middle": width / 2, "end": width - 4}[anchor]
        back = f'<rect x="{left:.1f}" y="{y - 19:.1f}" width="{width:.1f}" height="24" fill="var(--cream)"/>'
    return back + text(f"{x:.1f}", f"{y:.1f}", words, 22, weight, anchor, fill, extra)


def frame(w, h):
    return f'<rect width="{w}" height="{h}" fill="none" stroke="var(--rule)" stroke-width="1.5"/>'


def scaler(values, low, high, pad=0.04):
    a, b = float(np.min(values)), float(np.max(values))
    a, b = a - (b - a) * pad, b + (b - a) * pad
    return lambda v: low + (np.asarray(v, dtype=float) - a) / (b - a) * (high - low)


# ---- Charts ----


def dumbbells(
    rows, names, w=936, label_w=250, row=60, low=0.0, high=1.0, ticks=(0, 0.5, 1), digits=2, alt=""
):
    """Two values per row on one scale. rows: (label, small label, first, second). Open dot = first."""
    top, right = 44, 60

    def x(v):
        return label_w + (v - low) / (high - low) * (w - label_w - right)

    bottom = top + row * len(rows)
    body = ring(label_w + 9, 12) + label(label_w + 26, 20, names[0])
    second = label_w + 26 + len(names[0]) * 11.8 + 34
    body += dot(second, 12, 9) + label(second + 17, 20, names[1])
    for t in ticks:
        body += line([(x(t), top), (x(t), bottom)], "var(--hair)", 1.5)
        body += label(x(t), bottom + 28, f"{t:g}", anchor="middle", fill="var(--ink2)", kind="axis")
    for i, (name, small, first, then) in enumerate(rows):
        y = top + row * (i + 0.5)
        body += text(0, y + (0 if small else 8), name, 23, 600)
        if small:
            body += label(0, y + 26, small, fill="var(--ink2)")
        body += (
            line([(x(first), y), (x(then), y)], "var(--c)", 3)
            + ring(x(first), y)
            + dot(x(then), y, 9)
        )
        # The values sit outside the pair of dots, so nothing collides.
        side = 1 if then >= first else -1
        body += label(
            x(first) - 18 * side,
            y + 8,
            f"{first:.{digits}f}",
            400,
            "end" if side > 0 else "start",
            halo=True,
        )
        body += label(
            x(then) + 18 * side,
            y + 8,
            f"{then:.{digits}f}",
            700,
            "start" if side > 0 else "end",
            halo=True,
        )
    return svg(w, bottom + 32, body, label=escape(alt))


def bars(rows, w=936, label_w=250, row=42, strong=(0,), vmax=None, shown="{:.2f}", alt=""):
    """Thin horizontal bars from zero. rows: (label, value). Strong rows are solid."""
    vmax = vmax or max(abs(v) for _, v in rows)
    body = ""
    for i, (name, value) in enumerate(rows):
        y, solid = row * (i + 0.5), i in strong
        length = max(abs(value) / vmax * (w - label_w - 96), 2)
        body += label(0, y + 8, name, 600 if solid else 400)
        body += f'<rect x="{label_w}" y="{y - 9:.1f}" width="{length:.1f}" height="18" fill="var(--c)" opacity="{1 if solid else 0.42}"/>'
        body += label(label_w + length + 12, y + 8, shown.format(value), 700 if solid else 400)
    body += line([(label_w, 2), (label_w, row * len(rows) - 2)], "var(--navy)", 1.5)
    return svg(w, row * len(rows), body, label=escape(alt))


def trend(heading, xs, ys, pick, shown, ticks, w=290, h=170, right=False):
    """A small line chart with one highlighted point and its value."""
    fx, fy = scaler(xs, 12, w - 14, 0), scaler(ys, h - 44, 62)
    points = list(zip(fx(xs), fy(ys), strict=True))
    body = label(0, 18, heading, 600) + line([(0, h - 28), (w, h - 28)], "var(--navy)", 1.5)
    body += line(points, "var(--c)", 2.5)
    for value, (x, y) in zip(xs, points, strict=True):
        body += dot(x, y, 9) if value == pick else dot(x, y, 4.5, "var(--cream)", "var(--c)", 2)
    x, y = points[list(xs).index(pick)]
    body += label(x + 10, y - 16, shown, 700) if right else label(x, y - 17, shown, 700, "middle")
    for t in ticks:
        body += label(fx(t), h - 3, t, anchor="middle", fill="var(--ink2)", kind="axis")
    return svg(w, h, body, label=escape(heading))


class Flow:
    """A flow diagram in textbook style: thin square boxes, thin arrows, text of at least 22 px."""

    def __init__(self, w=936, h=300):
        self.w, self.h, self.size, self.width, self.head = w, h, 24, 2, 10
        self.nodes, self.front, self.back = {}, [], []

    def node(self, key, x, y, w, h, html, style="line", size=22, cls=""):
        fill, stroke, ink = {
            "line": ("none", "var(--navy)", "var(--navy)"),
            "pale": ("var(--hair)", "none", "var(--navy)"),
            "solid": ("var(--c)", "none", "#FFFFFF"),
        }[style]
        self.nodes[key] = (x, y, w, h)
        self.front.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
            f'<foreignObject x="{x}" y="{y}" width="{w}" height="{h}"><div class="node" style="font-size:{size}px;color:{ink}"><div>{html}</div></div></foreignObject>'
        )
        return self

    def port(self, key, side, shift=0):
        x, y, w, h = self.nodes[key]
        return {
            "r": (x + w, y + h / 2 + shift),
            "l": (x, y + h / 2 + shift),
            "t": (x + w / 2 + shift, y),
            "b": (x + w / 2 + shift, y + h),
        }[side]

    def edge(
        self,
        a,
        b,
        sides="rl",
        label="",
        via=(),
        shift=(0, 0),
        at=None,
        anchor="middle",
        dash="",
    ):
        p, q = self.port(a, sides[0], shift[0]), self.port(b, sides[1], shift[1])
        gap = 4  # leave a little air between arrowhead and box
        dx, dy = {"l": (-gap, 0), "r": (gap, 0), "t": (0, -gap), "b": (0, gap)}[sides[1]]
        self.back.append(
            arrow([p, *via, (q[0] + dx, q[1] + dy)], "var(--navy)", self.width, self.head, dash)
        )
        if label:
            x, y = at or ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 - 8)
            self.front.append(text(x, y, label, self.size * 0.93, 600, anchor, "var(--ink)"))
        return self

    def svg(self, label=""):
        return svg(self.w, self.h, "".join(self.back + self.front), "flow", label)
