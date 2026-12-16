"""Pytest setup shared by every project."""

import os

import pytest


def pytest_collection_modifyitems(items):
    if not os.getenv("CI"):
        return
    skip = pytest.mark.skip(reason="heavy test: run it locally or on Colab")
    for item in items:
        if "heavy" in item.keywords:
            item.add_marker(skip)
