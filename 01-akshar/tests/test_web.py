"""The browser demo must give the same answers as the Python code. Needs Node, not weights."""

import json
import runpy
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.cnn import CNN
from src.labels import CHARS, ROMAN
from src.preprocess import open_image, preprocess

HERE = Path(__file__).parent
PICTURES = [*sorted(HERE.glob("golden/files/*.png")), *sorted(HERE.glob("../app/examples/*.png"))]


def in_the_browser(weights: Path, pictures: list[Image.Image], folder: Path) -> dict:
    (folder / "sizes.json").write_text(json.dumps([p.size for p in pictures]))
    (folder / "pixels.bin").write_bytes(b"".join(p.tobytes() for p in pictures))
    script = HERE / "web_check.mjs"
    command = ["node", script, weights, folder / "sizes.json", folder / "pixels.bin"]
    done = subprocess.run(command, capture_output=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.skipif(not shutil.which("node"), reason="Node is not installed")
def test_browser_and_python_agree(tmp_path):
    torch.manual_seed(0)
    model = CNN()
    model(torch.rand(64, 1, 32, 32))  # gives batch norm something other than 0 and 1
    model.eval().save(tmp_path / "m.safetensors", CHARS)

    pictures = [open_image(path.read_bytes()) for path in PICTURES]
    # Dark pencil on grey paper, not square, with a little grain: closer to a photo.
    photo = np.full((470, 610), 190.0) + np.random.default_rng(0).normal(0, 4, (470, 610))
    photo[100:120, 150:420], photo[100:390, 300:322] = 60, 70
    pictures.append(Image.fromarray(photo.clip(0, 255).astype(np.uint8)))
    # A stroke whose edge is exactly on the ink limit: 51 / 255 = 0.2.
    limit = np.zeros((32, 32), np.uint8)
    limit[4:28, 10:20], limit[4:28, 20] = 255, 51
    pictures.append(Image.fromarray(limit))

    web = in_the_browser(tmp_path / "m.safetensors", pictures, tmp_path)
    assert (web["labels"], web["roman"]) == (CHARS, ROMAN)
    assert web["sure"] == runpy.run_path(str(HERE / "../app/app.py"), run_name="smoke")["SURE"]

    images = np.stack([preprocess(p) for p in pictures])
    got = np.array([r["image"] for r in web["results"]]).reshape(-1, 32, 32)
    np.testing.assert_allclose(got, images, atol=1e-4)
    with torch.inference_mode():
        probs = model(torch.from_numpy(images)[:, None]).softmax(1).numpy()
    np.testing.assert_allclose([r["probs"] for r in web["results"]], probs, atol=1e-4)
