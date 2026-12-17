"""Turn any photo into the square the models expect. Training, notebooks and app share this."""

import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps


def to_square(image: Image.Image, side: int) -> np.ndarray:
    """Turn the photo upright, cut the largest square from its middle and shrink it.

    Returns uint8, side x side x 3.
    """
    image = ImageOps.exif_transpose(image).convert("RGB")
    short = min(image.size)
    left, top = (image.width - short) // 2, (image.height - short) // 2
    box = (left, top, left + short, top + short)
    return np.asarray(image.resize((side, side), Image.BILINEAR, box=box))


def open_square(data: bytes, side: int) -> np.ndarray:
    """The same, from the raw bytes of one image file. Raises OSError if it is not an image."""
    return to_square(Image.open(io.BytesIO(data)), side)


def as_input(images, side: int, device="cpu") -> torch.Tensor:
    """uint8 images (n x 256 x 256 x 3) to the floats from 0 to 1 that the models take."""
    x = torch.tensor(np.asarray(images)).to(device, non_blocking=True)
    x = x.permute(0, 3, 1, 2).float() / 255
    return F.interpolate(x, (side, side), mode="bilinear", antialias=True)
