"""A fast check that needs no model weights: the app imports."""

import runpy
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def test_app_imports():
    app = runpy.run_path(str(PROJECT / "app" / "app.py"), run_name="smoke")
    assert "demo" in app
