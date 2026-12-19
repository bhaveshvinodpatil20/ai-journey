"""The demo page must give the same answers as the Python code. No trained weights needed."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.ops import batched_nms

from src import rtdetr, ssdlite
from src.export_onnx import PlainDETR, PlainSSD, export
from src.labels import DAMAGE

HERE = Path(__file__).parent


@pytest.mark.skipif(not shutil.which("node"), reason="Node is not installed")
def test_browser_and_python_agree(tmp_path):
    rng = np.random.default_rng(0)
    photos = []
    for width, height in ((640, 400), (333, 501), (120, 97), (160, 160)):
        coarse = Image.fromarray(rng.integers(0, 256, (9, 12, 3), np.uint8))
        grain = rng.normal(0, 12, (height, width, 3))
        photo = np.asarray(coarse.resize((width, height), Image.BICUBIC)) + grain
        photos.append(Image.fromarray(photo.clip(0, 255).astype(np.uint8)))
    corner, size = rng.random((60, 2)) * 0.5, rng.random((60, 2)) * 0.4 + 0.1
    boxes, scores = np.concatenate([corner, corner + size], 1), rng.random((60, 4)) ** 2
    counts = [[0, 0, 0, 0], [1, 1, 0, 0], [0, 0, 0, 1], [1, 0, 1, 0], [0, 0, 0, 2], [0, 0, 3, 0]]
    (tmp_path / "sizes.json").write_text(json.dumps([p.size for p in photos]))
    (tmp_path / "pixels.bin").write_bytes(b"".join(p.convert("RGBA").tobytes() for p in photos))
    (tmp_path / "boxes.json").write_text(
        json.dumps({"boxes": boxes.tolist(), "scores": scores.tolist(), "overlap": 0.5})
    )
    (tmp_path / "counts.json").write_text(json.dumps(counts))
    command = ["node", HERE / "web_check.mjs", tmp_path]
    done = subprocess.run(command, capture_output=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    web = json.loads(done.stdout)

    for label, damage in zip(web["damage"], DAMAGE, strict=True):
        assert (label["key"], label["en"], label["hi"]) == (damage.key, damage.en, damage.hi)
        assert label["points"] == damage.points

    for photo, got in zip(photos, web["inputs"], strict=True):
        x = np.asarray(photo.resize((160, 160), Image.BILINEAR)).transpose(2, 0, 1) / 255
        # Allow one of 255 steps: two versions of Pillow already differ by that much.
        np.testing.assert_allclose(np.reshape(got, (3, 160, 160)), x, atol=1.01 / 255)

    row, label = np.nonzero(scores >= 0.3)
    flat = [torch.from_numpy(a) for a in (boxes[row], scores[row, label], label)]
    keep = batched_nms(*flat, 0.5).numpy()
    assert len(web["all"]) == len(row) == sum(web["counted"])
    assert len(keep) < len(row)
    assert [one["label"] for one in web["kept"]] == label[keep].tolist()
    np.testing.assert_allclose([one["box"] for one in web["kept"]], boxes[row[keep]], atol=1e-6)

    levels = [(p["points"], p["key"]) for p in web["priorities"]]
    assert levels == [
        (0, "none"), (2, "low"), (3, "medium"), (3, "medium"), (6, "high"), (6, "high")
    ]  # fmt: skip


def test_ssdlite_in_onnx_gives_the_same_boxes(tmp_path):
    import onnxruntime

    torch.manual_seed(0)
    model = ssdlite.build().eval()
    file = export(PlainSSD(model), tmp_path / "ssd.onnx")
    assert file.stat().st_size < 6e6
    x = torch.rand(1, 3, ssdlite.SIDE, ssdlite.SIDE)
    boxes, scores = onnxruntime.InferenceSession(file).run(None, {"photo": x.numpy()})
    assert boxes.shape == scores.shape == (3234, 4)

    model.score_thresh, model.topk_candidates, model.detections_per_img = 0.0, 3234, 5000
    with torch.inference_mode():
        found = model([x[0]])[0]
    row, label = np.nonzero(scores > 0)
    flat = [torch.from_numpy(a) for a in (boxes[row], scores[row, label], label)]
    keep = batched_nms(*flat, model.nms_thresh)[:200].numpy()
    np.testing.assert_allclose(
        np.sort(scores[row, label][keep]), np.sort(found["scores"][:200]), atol=2e-3
    )
    best = int(found["scores"].argmax())
    overlap = np.abs(boxes[row[keep]] - found["boxes"][best].numpy() / ssdlite.SIDE).max(1)
    assert overlap.min() < 5e-3


def test_rtdetr_in_onnx_gives_the_same_boxes(tmp_path):
    import onnxruntime

    torch.manual_seed(0)
    plain = PlainDETR(rtdetr.build().eval())
    file = export(plain, tmp_path / "detr.onnx")
    assert file.stat().st_size < 45e6
    x = torch.rand(1, 3, rtdetr.SIDE, rtdetr.SIDE)
    boxes, scores = onnxruntime.InferenceSession(file).run(None, {"photo": x.numpy()})
    with torch.inference_mode():
        real_boxes, real_scores = (part.numpy() for part in plain(x))
    assert boxes.shape == scores.shape == (300, 4)
    # With random weights the 300 places are nearly tied, so their order can differ a little.
    np.testing.assert_allclose(np.sort(scores, 0), np.sort(real_scores, 0), atol=0.02)
    np.testing.assert_allclose(boxes.mean(0), real_boxes.mean(0), atol=0.02)
