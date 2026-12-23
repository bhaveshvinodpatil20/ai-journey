import numpy as np
import pytest

from src.errors import add_noise, aligned, chrf, confusions, group_of, is_stuck, recall_by_group


def test_groups():
    assert group_of("4800") == "number" and group_of("12वीं") == "number"
    assert group_of("gmt") == "english" and group_of("हॉकी") == "english"
    assert group_of("सचिन") == "name" and group_of("किसान") == "other"


def test_missing_and_extra_words():
    assert list(aligned("मेरा नाम राज", "मेरा राज")) == [
        ("मेरा", "मेरा"),
        ("नाम", None),
        ("राज", "राज"),
    ]
    assert list(aligned("मेरा राज", "मेरा राज है"))[-1] == (None, "है")


def test_recall_and_confusions():
    said, written = ["सचिन ने 100 रन बनाए"], ["सचीन ने 100 रन बनाये"]
    table = recall_by_group(said, written)
    assert table.right["name"] == 0 and table.right["number"] == 1
    assert table.right["other"] == pytest.approx(2 / 3)
    assert confusions(said, written)[("सचिन", "सचीन")] == 1


def test_chrf():
    assert chrf(["The white smoke"], ["the white smoke"]) == pytest.approx(1)
    near, far = chrf(["He was transferred"], ["He was transfer"]), chrf(["He was here"], ["xyz"])
    assert 0.5 < near < 1 and far == 0


def test_is_stuck():
    assert is_stuck("The news of " * 10)
    assert not is_stuck("The white smoke has been shown in the television reports.")


def test_noise_has_the_asked_strength():
    voice = 0.1 * np.sin(np.arange(16_000) / 10).astype(np.float32)
    noise = add_noise(voice, 10) - voice
    assert 10 * np.log10(np.mean(voice**2) / np.mean(noise**2)) == pytest.approx(10, abs=0.1)
