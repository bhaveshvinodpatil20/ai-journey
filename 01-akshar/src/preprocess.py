"""Turn any picture of one character into what the models were trained on.

The dataset shows white ink on black. Each character is cropped, scaled so that its longest side is
28 pixels, and centred in a 32 x 32 frame. A drawing or a photo must look the same before it
reaches a model, so the app, the API and the tests all come through here.
"""

import io

import numpy as np
from PIL import Image, ImageOps

SIZE = 32
INNER = 28  # longest side of the character, which leaves a 2 pixel margin


class NoInkError(ValueError):
    """The picture is blank."""


def open_image(data: bytes) -> Image.Image:
    """Decode image bytes, turn phone photos upright and put transparency on white paper."""
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    if image.has_transparency_data:
        image = image.convert("RGBA")
        paper = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(paper, image)
    return image.convert("L")


def otsu(gray: np.ndarray) -> float:
    """The threshold that best separates ink from paper."""
    hist = np.bincount(gray.astype(np.uint8).ravel(), minlength=256).astype(float)
    levels = np.arange(256)
    weight = np.cumsum(hist)
    total = np.cumsum(hist * levels)
    rest = weight[-1] - weight
    ok = (weight > 0) & (rest > 0)
    gap = np.zeros(256)
    gap[ok] = total[ok] / weight[ok] - (total[-1] - total[ok]) / rest[ok]
    return float(np.argmax(weight * rest * gap**2))


def preprocess(image: Image.Image) -> np.ndarray:
    """Return a 32 x 32 float32 array: 0 is paper, 1 is ink."""
    image = image.convert("L")
    image.thumbnail((1024, 1024))  # a 12 MP photo holds no more detail than we need
    gray = np.asarray(image, dtype=np.float32)
    edge = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    if np.median(edge) > 127:  # dark ink on light paper
        gray = 255 - gray
    if gray.max() - gray.min() < 40:
        raise NoInkError("the picture looks blank")

    ink = gray > otsu(gray)
    paper, pen = np.median(gray[~ink]), np.percentile(gray[ink], 90)
    gray = np.clip((gray - paper) / max(pen - paper, 1), 0, 1)

    # Crop on faint strokes too, but not on the grain of the paper.
    strokes = gray > 0.2
    rows, cols = np.flatnonzero(strokes.any(1)), np.flatnonzero(strokes.any(0))
    crop = Image.fromarray(gray[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1])
    scale = INNER / max(crop.size)
    width, height = (max(1, round(side * scale)) for side in crop.size)
    if (width, height) != crop.size:
        crop = crop.resize((width, height), Image.Resampling.BOX if scale < 1 else Image.BICUBIC)
    out = np.zeros((SIZE, SIZE), dtype=np.float32)
    top, left = (SIZE - height) // 2, (SIZE - width) // 2
    out[top : top + height, left : left + width] = np.clip(np.asarray(crop), 0, 1)
    return out / out.max()


def preprocess_bytes(data: bytes) -> np.ndarray:
    return preprocess(open_image(data))
