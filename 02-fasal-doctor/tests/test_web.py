"""The browser demo must give the same answers as the Python code. No trained weights needed."""

import json
import runpy
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.gradcam import grad_cam, overlay
from src.labels import LABELS
from src.preprocess import as_input, to_square
from src.transfer import TransferNet

HERE = Path(__file__).parent


def pictures() -> list[Image.Image]:
    """The example photos, plus made-up ones that are wide, tall, small and odd-sized."""
    rng = np.random.default_rng(0)
    made = []
    for width, height in ((640, 400), (333, 501), (120, 97), (256, 256)):
        coarse = Image.fromarray(rng.integers(0, 256, (9, 12, 3), np.uint8))
        grain = rng.normal(0, 12, (height, width, 3))
        photo = np.asarray(coarse.resize((width, height), Image.BICUBIC)) + grain
        made.append(Image.fromarray(photo.clip(0, 255).astype(np.uint8)))
    examples = sorted((HERE / "../app/examples").glob("*.jpg"))
    return made + [Image.open(path).convert("RGB") for path in examples]


@pytest.mark.skipif(not shutil.which("node"), reason="Node is not installed")
def test_browser_and_python_agree(tmp_path):
    photos = pictures()
    cells = np.random.default_rng(1).random((7, 7)).astype(np.float32)
    (tmp_path / "sizes.json").write_text(json.dumps([p.size for p in photos]))
    (tmp_path / "pixels.bin").write_bytes(b"".join(p.convert("RGBA").tobytes() for p in photos))
    (tmp_path / "heat.json").write_text(json.dumps(cells.ravel().tolist()))
    files = [tmp_path / name for name in ("sizes.json", "pixels.bin", "heat.json")]
    command = ["node", HERE / "web_check.mjs", *files]
    done = subprocess.run(command, capture_output=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    web = json.loads(done.stdout)

    names = [(label.key, label.en, label.hi) for label in LABELS]
    assert [tuple(label.values()) for label in web["labels"]] == names
    assert web["sure"] == runpy.run_path(str(HERE / "../app/app.py"), run_name="smoke")["SURE"]

    large = torch.nn.functional.interpolate(
        torch.from_numpy(cells)[None, None], (224, 224), mode="bilinear", align_corners=False
    )[0, 0].numpy()
    heat = large / large.max()
    np.testing.assert_allclose(np.reshape(web["heat"], (224, 224)), heat, atol=1e-5)
    for photo, result in zip(photos, web["results"], strict=True):
        x = as_input(to_square(photo, 256)[None], 224)[0]
        got = np.reshape(result["input"], (3, 224, 224))
        # Allow one of 255 steps of grey: Pillow 13 shrinks the long side first and older versions
        # always the width, so even two versions of Pillow differ by that much.
        np.testing.assert_allclose(got, x, atol=1.01 / 255)
        square = np.uint8(np.rint(x.permute(1, 2, 0).numpy() * 255))
        painted = np.reshape(result["painted"], (224, 224, 4))[..., :3]
        assert (
            np.abs(painted - overlay(square, heat).astype(float)).max() <= 2
        )  # grey, then rounding


def test_onnx_file_gives_the_same_answer_and_heatmap(tmp_path):
    import onnxruntime

    from src.export_onnx import export

    torch.manual_seed(0)
    model = TransferNet("efficientnet-b0")
    for part in model.modules():  # give batch norm something to work with: one batch is enough
        if isinstance(part, torch.nn.BatchNorm2d):
            part.train().momentum = 1.0
    with torch.no_grad():
        model(torch.rand(8, 3, 224, 224))
    model.eval()
    session = onnxruntime.InferenceSession(export(model, tmp_path / "model.onnx"))
    assert (tmp_path / "model.onnx").stat().st_size < 9e6

    x = torch.rand(1, 3, 224, 224)
    probs, heat = session.run(None, {"photo": x.numpy()})
    expected, cam = grad_cam(model, x)
    np.testing.assert_allclose(probs[0], expected, atol=2e-3)
    chosen = torch.from_numpy(heat[:, expected.argmax()][:, None])
    large = torch.nn.functional.interpolate(
        chosen, (224, 224), mode="bilinear", align_corners=False
    )[0, 0].numpy()
    np.testing.assert_allclose(large / max(large.max(), 1e-12), cam, atol=0.02)
