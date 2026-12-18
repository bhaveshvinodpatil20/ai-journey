"""The page must do the same as the Python code. No trained weights needed."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from src.dcgan import Generator
from src.export_onnx import Drawer, export
from src.kolam_gen import GeneratorSettings, generate
from src.metrics import check
from src.vae import VAE
from src.weights import slerp

HERE = Path(__file__).parent
APP = HERE.parent / "app"
SIZE = 640  # of the large canvas


@pytest.fixture(scope="module")
def web(tmp_path_factory):
    """What app/kolam.js makes of one kolam and two latent points."""
    if not shutil.which("node"):
        pytest.skip("Node is not installed")
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 64)).astype(np.float32)
    kolam = generate(GeneratorSettings(count=1)).images[0] / 255
    asked = {
        "a": a.tolist(),
        "b": b.tolist(),
        "steps": [0, 0.25, 0.5, 1],
        "picture": kolam.ravel().tolist(),
        "size": SIZE,
    }
    path = tmp_path_factory.mktemp("web") / "asked.json"
    path.write_text(json.dumps(asked))
    command = ["node", HERE / "web_check.mjs", path]
    done = subprocess.run(command, capture_output=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    return asked | json.loads(done.stdout)


def test_slider_takes_the_same_way(web):
    a, b = torch.tensor(web["a"]), torch.tensor(web["b"])
    for t, point in zip(web["steps"], web["way"], strict=True):
        np.testing.assert_allclose(point, slerp(a, b, t), atol=1e-5)


def test_random_points_follow_the_bell_curve(web):
    assert np.mean(web["random"]) == pytest.approx(0, abs=0.05)
    assert np.std(web["random"]) == pytest.approx(1, abs=0.05)


def test_painting_keeps_the_shape_that_the_model_drew(web):
    """Shrink the large picture again: every rule must still hold, for the very same kolam."""
    before = check(np.reshape(web["picture"], (1, 64, 64)))
    for key, pixels in web["painted"].items():
        theme = web["themes"][key]
        floor = np.array([int(theme["floor"][i : i + 2], 16) for i in (1, 3, 5)])
        flour = np.abs(np.reshape(pixels, (SIZE, SIZE, 4))[..., :3] - floor).sum(-1) > 60
        small = flour.reshape(64, SIZE // 64, 64, SIZE // 64).mean((1, 3))
        after = check(small[None])
        assert after.valid.all(), key
        assert (after.boards == before.boards).all(), key


@pytest.mark.parametrize("kind", [VAE, Generator])
def test_onnx_file_draws_the_same_picture(kind, tmp_path):
    import onnxruntime

    torch.manual_seed(0)
    net = kind()
    with torch.no_grad():  # give batch norm something to work with
        net(torch.rand(8, 1, 64, 64) if kind is VAE else torch.randn(8, net.latent))
    net.eval()
    path = export(net, tmp_path / "model.onnx")
    assert path.stat().st_size < 8e6
    z = torch.randn(1, net.latent)
    (picture,) = onnxruntime.InferenceSession(path).run(None, {"z": z.numpy()})
    expected = Drawer(net)(z).detach().numpy()
    assert picture.shape == (1, 64, 64)
    np.testing.assert_allclose(picture, expected, atol=5e-3)


def test_page_knows_the_size_of_the_latent_points():
    code = (APP / "app.js").read_text("utf-8")
    sizes = dict(re.findall(r'repo: "kolam-kala-(\w+)", latent: (\d+)', code))
    assert sizes == {"dcgan": str(Generator().latent), "vae": str(VAE().latent)}


def test_page_says_where_the_art_comes_from():
    page = (APP / "index.html").read_text("utf-8")
    assert "Tamil Nadu" in page and "not to replace the artists" in page
