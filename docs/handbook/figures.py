"""The figures that are drawn from the results, the data or the code of the projects."""

import re

import numpy as np
from components import ROOT, bars, dot, line, ring, square
from kit import svg
from PIL import Image

W, H = 291, 100  # one small plot on the cover


def ink(image, x, y, size, faint=70):
    """The bright strokes of a grey picture as one SVG path, `size` wide."""
    step = size / image.shape[1]
    path = ""
    for r, row in enumerate(image > faint):
        edges = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(int), [0]))))
        for a, b in edges.reshape(-1, 2):
            path += f"M{x + a * step:.1f} {y + r * step:.1f}h{(b - a) * step:.1f}v{step:.2f}h{-(b - a) * step:.1f}z"
    return f'<path d="{path}" fill="var(--c)"/>'


def letters():
    """Three handwritten letters from the examples of the demo."""
    folder = ROOT / "01-akshar/app/examples"
    body = ""
    for i, name in enumerate(("1-ka", "2-bha", "3-sha")):
        image = np.asarray(Image.open(folder / f"{name}.png").convert("L"))[5::10, 5::10]
        body += ink(255 - image, i * 97, 2, 96, 100)  # dark strokes on white paper
    return svg(W, H, body, label="Three handwritten Devanagari letters")


def kolams():
    """The first three kolams of the VAE, from the picture in the README."""
    image = np.asarray(Image.open(ROOT / "03-kolam-kala/assets/samples.png").convert("L"))
    body = ""
    for i in range(3):
        tile = image[176:336, 8 + i * 168 : 168 + i * 168]
        body += ink(tile, i * 97, 2, 96, 110)
    return svg(W, H, body, label="Three kolams drawn by the VAE")


def small_bars(values, strong, alt, top=None):
    top, row = top or max(values), H / len(values)
    body = ""
    for i, value in enumerate(values):
        opacity = 1 if i in strong else 0.42
        width = max(value / top * (W - 4), 2)
        body += f'<rect x="2" y="{row * i + row * 0.2:.1f}" width="{width:.1f}" height="{row * 0.6:.1f}" fill="var(--c)" opacity="{opacity}"/>'
    body += line([(1, 0), (1, H)], "var(--navy)", 1.5)
    return svg(W, H, body, label=alt)


def small_pairs(pairs, alt, low, high):
    body = ""
    for i, (first, then) in enumerate(pairs):
        y = H * (i + 0.5) / len(pairs)
        a, b = (12 + (v - low) / (high - low) * (W - 24) for v in (first, then))
        body += line([(0, y), (W, y)], "var(--hair)", 1.5)
        body += line([(a, y), (b, y)], "var(--c)", 3) + ring(a, y, 7) + dot(b, y, 8)
    return svg(W, H, body, label=alt)


def city():
    """The map of 08, read from its simulator, stretched to the width of the plot."""
    source = (ROOT / "08-dabbawala-dqn/app/city.js").read_text(encoding="utf-8")
    rows = re.findall(r'^\s*"([.#=PS]{12})",$', source, re.M)
    w, h = W / 12, H / 12
    body = ""
    for r, row in enumerate(rows):
        for c, tile in enumerate(row):
            fill = {"#": "var(--navy)", "P": "var(--c)", "=": "var(--cream)"}.get(
                tile, "var(--hair)"
            )
            fade = 0.5 if tile == "P" else 1
            body += f'<rect x="{c * w + 1:.1f}" y="{r * h + 0.7:.1f}" width="{w - 2:.1f}" height="{h - 1.4:.1f}" fill="{fill}" opacity="{fade}"/>'
            if tile == "S":
                body += square((c + 0.5) * w, (r + 0.5) * h, 8, "var(--c)")
    return svg(W, H, body, label="Street map of the delivery simulator")


def cover_plots():
    return {
        "01": letters(),
        "02": small_bars((98.6, 28.8), (1,), "Accuracy in the lab and in the field", 100),
        "03": kolams(),
        "04": small_pairs(
            ((0.297, 0.208), (0.427, 0.179)), "mAP in other countries and in India", 0.1, 0.5
        ),
        "05": small_bars((0.217, 0.050, 0.267, 0.850), (3,), "Hinglish accuracy of four models", 1),
        "06": small_bars((0.0, 0.67, 0.67, 0.73), (3,), "Hindi Recall@5 of four searches", 1),
        "07": small_bars((1.885, 1.572, 0.806, 0.261), (3,), "Word error rate of four models"),
        "08": city(),
        "09": small_bars((0.875, 0.312), (1,), "Citation accuracy, private and public index", 1),
    }


# Corn rust in 02: share recognised by EfficientNet-B0 (03_evaluation.ipynb)
RUST = [("Whole photo", 99.5), ("Leaf painted over", 99.0), ("Black background removed", 64.9)]


def rust_bars():
    return bars(
        RUST,
        label_w=310,
        strong=(1,),
        vmax=100,
        row=46,
        shown="{:.1f}%",
        alt="Corn rust recognised in changed lab photos",
    )


def kolam_rows():
    """The first five kolams of our program, the VAE and the GAN, from the picture in the README."""
    image = np.asarray(Image.open(ROOT / "03-kolam-kala/assets/samples.png").convert("L"))
    body = ""
    for r in range(3):
        for i in range(5):
            tile = image[8 + r * 168 : 168 + r * 168, 8 + i * 168 : 168 + i * 168]
            body += ink(tile, i * 196 + 10, r * 138, 130, 110)
    return svg(936, 410, body, label="Kolams drawn by the program, the VAE and the GAN")
