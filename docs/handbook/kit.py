"""The project list, plain SVG helpers and QR codes. Colours come from theme.css."""

import re

import qrcode

REPO = "https://github.com/bhaveshvinodpatil20/ai-journey"
HUB = "https://huggingface.co/ai-journey-india"
RAJ, BHAVESH = "Raj Patil", "Bhavesh Patil"

# CSS class, name
TYPES = [
    ("vis", "Image classification"),
    ("gen", "Generative models"),
    ("det", "Object detection"),
    ("nlp", "Language"),
    ("asr", "Speech"),
    ("rl", "Reinforcement learning"),
    ("cap", "Capstone"),
]

SPACES = "https://huggingface.co/spaces/"

# project: (name, type class, who built the baseline, who built the challenger, demo, folder)
PROJECTS = {
    "01": ("Akshar", "vis", RAJ, BHAVESH, SPACES + "ai-journey-india/akshar", "01-akshar"),
    "02": (
        "Fasal Doctor",
        "vis",
        BHAVESH,
        RAJ,
        SPACES + "ai-journey-india/fasal-doctor",
        "02-fasal-doctor",
    ),
    "03": (
        "Kolam Kala",
        "gen",
        RAJ,
        BHAVESH,
        SPACES + "ai-journey-india/kolam-kala",
        "03-kolam-kala",
    ),
    "04": (
        "Sadak Suraksha",
        "det",
        BHAVESH,
        RAJ,
        SPACES + "ai-journey-india/sadak-suraksha",
        "04-sadak-suraksha",
    ),
    "05": (
        "Bhasha Bodh",
        "nlp",
        RAJ,
        BHAVESH,
        SPACES + "ai-journey-india/bhasha-bodh",
        "05-bhasha-bodh",
    ),
    "06": (
        "Samvidhan Saathi",
        "nlp",
        BHAVESH,
        RAJ,
        SPACES + "rajpatil1390/samvidhan-saathi",
        "06-samvidhan-saathi",
    ),
    "07": ("Awaaz", "asr", RAJ, BHAVESH, SPACES + "Bhavesh2039/awaaz", "07-awaaz"),
    "08": (
        "Dabbawala DQN",
        "rl",
        BHAVESH,
        RAJ,
        SPACES + "ai-journey-india/dabbawala-dqn",
        "08-dabbawala-dqn",
    ),
    "09": ("Kisan Mitra", "cap", "", "", SPACES + "rajpatil1390/kisan-mitra", "09-kisan-mitra"),
}


def short_url(url):
    return re.sub(r"^https://|/$", "", url)


def type_name(key):
    return dict(TYPES)[key]


# ---- SVG ----


def svg(w, h, body, cls="", label=""):
    """An SVG that fills the width of its container. `w` x `h` is its own coordinate system."""
    return f'<svg class="{cls}" viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{label}">{body}</svg>'


def text(x, y, s, size=14, weight=400, anchor="start", fill="var(--navy)", extra=""):
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill}" {extra}>{s}</text>'


def line(points, color="var(--ink)", width=3, dash="", extra=""):
    d = "M" + " L".join(f"{x:g} {y:g}" for x, y in points)
    dash = f'stroke-dasharray="{dash}"' if dash else ""
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round" {dash} {extra}/>'


def arrow(points, color="var(--ink)", width=3, head=11, dash=""):
    """A polyline with a solid arrowhead at its last point."""
    (x0, y0), (x1, y1) = points[-2:]
    length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 or 1
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    bx, by = x1 - ux * head, y1 - uy * head
    px, py = -uy * head * 0.62, ux * head * 0.62
    body = line([*points[:-1], (bx, by)], color, width, dash)
    return (
        body
        + f'<path d="M{x1:g} {y1:g}L{bx + px:g} {by + py:g}L{bx - px:g} {by - py:g}z" fill="{color}"/>'
    )


def qr(url):
    """A QR code as plain SVG, with the four-module quiet zone scanners need."""
    code = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, border=4)
    code.add_data(url)
    code.make(fit=True)
    grid = code.get_matrix()
    path = "".join(
        f"M{x} {y}h1v1h-1z" for y, row in enumerate(grid) for x, on in enumerate(row) if on
    )
    n = len(grid)
    return (
        f'<svg class="qr" data-url="{url}" viewBox="0 0 {n} {n}" shape-rendering="crispEdges" role="img" aria-label="QR code for {url}">'
        f'<path d="M0 0h{n}v{n}H0z" fill="#FFFFFF"/><path d="{path}" fill="#14213D"/></svg>'
    )
