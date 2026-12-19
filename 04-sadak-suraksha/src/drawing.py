"""Pictures for the notebooks: photos with boxes, and one style for all charts."""

import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src import data
from src.data import Photo
from src.labels import NAMES
from src.metrics import Boxes

INK, MUTED, BLUE, ORANGE, GREEN = "#191919", "#666666", "#257de0", "#f47230", "#2f8467"
COLORS = ("#56b4e9", "#2fc79a", "#f0e442", "#ff8a3d")  # one for each class, as on the demo page
CREDIT = "Photos: RDD2022 by Arya et al. (2022), CC BY-SA 4.0"


def use_our_style() -> None:
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#d0d0d0",
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": "#ebebeb",
            "legend.frameon": False,
        }
    )


def draw_boxes(ax, boxes: Boxes, size, colors=COLORS, style="-", names=True) -> None:
    """Boxes on a picture that is `size` = (width, height) pixels large."""
    width, height = size
    for k, (x1, y1, x2, y2) in enumerate(boxes.xyxy):
        color = colors[boxes.label[k]]
        frame = plt.Rectangle(
            (x1 * width, y1 * height), (x2 - x1) * width, (y2 - y1) * height, fill=False
        )
        frame.set(edgecolor=color, linewidth=1.8, linestyle=style)
        frame.set_path_effects([effects.withStroke(linewidth=3.4, foreground="black")])
        ax.add_patch(frame)
        if names:
            text = NAMES[boxes.label[k]].split()[0]
            if boxes.score is not None:
                text += f" {boxes.score[k]:.0%}"
            note = ax.text(x1 * width, y1 * height - 4, text, color=color, fontsize=7)
            note.set_path_effects([effects.withStroke(linewidth=2, foreground="black")])
            note.set_clip_on(True)


def show(photos, boxes, titles=(), columns=4, side=3.1, title="", truth=None) -> None:
    """Photos in a grid. `truth` adds the real boxes as white dashed lines."""
    rows = -(-len(photos) // columns)
    fig, axes = plt.subplots(
        rows, columns, figsize=(columns * side, rows * side * 1.08 + 0.4), squeeze=False
    )
    for ax in axes.flat:
        ax.axis("off")
    for k, (photo, ax) in enumerate(zip(photos, axes.flat, strict=False)):
        picture = open_photo(photo)
        ax.imshow(picture, aspect="auto")
        if truth is not None:
            draw_boxes(ax, truth[k], picture.size, ["white"] * len(NAMES), "--", names=False)
        draw_boxes(ax, boxes[k], picture.size)
        ax.set_title(titles[k] if len(titles) else photo.name, fontsize=8)
    fig.suptitle(title, color=INK, fontsize=11)
    fig.text(0.5, 0.004, CREDIT, ha="center", color=MUTED, fontsize=7)
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    plt.show()


def open_photo(photo: Photo) -> Image.Image:
    with Image.open(data.PHOTOS / f"{photo.name}.jpg") as image:
        return image.convert("RGB")


def pick(photos: list[Photo], wanted, count: int, seed=0) -> list[int]:
    """`count` random positions in `photos` where `wanted(photo)` is true."""
    fits = [i for i, photo in enumerate(photos) if wanted(photo)]
    return np.random.default_rng(seed).permutation(fits)[:count].tolist()
