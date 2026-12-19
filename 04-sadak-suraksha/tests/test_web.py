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


def run_onnx(file: Path, x: torch.Tensor) -> list[np.ndarray]:
    import onnxruntime

    return onnxruntime.InferenceSession(file).run(None, {"photo": x.numpy()})


def lively(model: ssdlite.RoadSSD) -> ssdlite.RoadSSD:
    """A random SSDLite that reacts to the photo. Fresh from the factory it nearly always gives the
    same answer, and then even a wrong export would look right."""
    for part in model.modules():  # give batch norm something to work with: one batch is enough
        if isinstance(part, torch.nn.BatchNorm2d):
            part.train().momentum = 1.0
    with torch.no_grad():
        model.head(
            list(model.backbone(torch.rand(4, 3, ssdlite.SIDE, ssdlite.SIDE) * 2 - 1).values())
        )
        for head in (model.head.classification_head, model.head.regression_head):
            for block in head.module_list:
                block[1].weight *= 10
    return model.eval()


def test_ssdlite_in_onnx_gives_the_same_boxes(tmp_path):
    """Compared before non-maximum suppression. With random weights many scores are tied, and which
    of them survives would depend on the processor."""
    torch.manual_seed(0)
    model = lively(ssdlite.build())
    file = export(PlainSSD(model), tmp_path / "ssd.onnx")
    assert file.stat().st_size < 6e6
    x = torch.rand(1, 3, ssdlite.SIDE, ssdlite.SIDE)
    boxes, scores = run_onnx(file, x)

    with torch.inference_mode():  # what torchvision does inside the model
        images, _ = model.transform([x[0]])
        features = list(model.backbone(images.tensors).values())
        answer, anchors = model.head(features), model.anchor_generator(images, features)
        real = model.box_coder.decode_single(answer["bbox_regression"][0], anchors[0])
        real = real.clamp(0, ssdlite.SIDE) / ssdlite.SIDE
        real_scores = answer["cls_logits"][0].softmax(1)[:, 1:]
    assert boxes.shape == scores.shape == (3234, 4)
    # The weights have 16 bits, so a few numbers are off by up to 0.06. With a mistake in the
    # export, such as a wrong factor, the largest difference is above 0.5, the average above 0.02.
    for ours, theirs in ((boxes, real), (scores, real_scores)):
        apart = np.abs(ours - theirs.numpy())
        assert apart.max() < 0.2 and apart.mean() < 0.005


def test_rtdetr_in_onnx_gives_the_same_boxes(tmp_path):
    """The network picks its best 300 places, and with random weights that choice depends on the
    processor. So it gets a small photo here, and as many queries as there are places: 336."""
    torch.manual_seed(0)
    net = rtdetr.build().eval()
    plain = PlainDETR(net)
    plain.side, net.config.num_queries = 128, 16 * 16 + 8 * 8 + 4 * 4
    file = export(plain, tmp_path / "detr.onnx")
    assert file.stat().st_size < 45e6
    x = torch.rand(1, 3, plain.side, plain.side)
    found = torch.from_numpy(np.concatenate(run_onnx(file, x), 1))
    with torch.inference_mode():
        real = torch.cat(plain(x), 1)
    assert found.shape == real.shape == (336, 8)
    apart = torch.cdist(found, real, p=float("inf"))  # the order doesn't matter: it is a set
    assert apart.min(0).values.max() < 0.01 and apart.min(1).values.max() < 0.01
