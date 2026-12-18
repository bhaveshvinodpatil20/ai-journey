"""The generator must follow its own rules, and give everybody the same data."""

import json

import numpy as np
import pytest

from src.kolam_gen import (
    DATA,
    GeneratorSettings,
    allowed,
    codes,
    count_loops,
    draw,
    fingerprint,
    four_turns,
    generate,
    load,
    random_boards,
    reachable,
    save,
)

SMALL = GeneratorSettings(count=300, val=50, test=50)


@pytest.fixture(scope="module")
def kolams():
    return generate(SMALL)


def test_a_quarter_turn_changes_nothing(kolams):
    for turned in four_turns(kolams.images):
        assert (turned == kolams.images).all()


def test_all_kolams_are_different(kolams):
    assert len(kolams) == 300 and len(set(codes(kolams.boards))) == 300


def test_turned_and_mirrored_copies_have_the_same_name(kolams):
    boards = kolams.boards[:20].copy()
    boards[:, 0, 1] ^= True  # no longer the same after a turn, so this is a real test
    for copy in (*four_turns(boards), *four_turns(boards[:, :, ::-1])):
        assert codes(copy) == codes(boards)


def test_most_dots_hang_together(kolams):
    assert (reachable(kolams.boards) >= SMALL.hang_together).all()


def test_loops_that_we_can_count_by_hand():
    dots, sides = allowed("square")
    closed = dots
    one_open = dots.copy()
    one_open[6, 7] = True  # two circles become one figure of eight
    # 49 circles, then 48. With all sides open, a square of 7 x 7 dots needs 7 lines.
    assert count_loops(np.stack([closed, one_open, dots | sides])).tolist() == [49, 48, 7]


def test_every_side_open_or_closed_is_drawn_the_same_from_both_cells():
    """The lines of neighbouring cells meet: no step at the border between them."""
    dots, sides = allowed("square")
    picture = draw((dots | sides)[None])[0].astype(int)
    assert (picture == picture.T).all() and (picture == picture[::-1]).all()


def test_same_seed_same_kolams(kolams, tmp_path):
    assert fingerprint(generate(SMALL).boards) == fingerprint(kolams.boards)
    save(kolams, SMALL, tmp_path)
    facts = json.loads((tmp_path / "generator_settings.json").read_text("utf-8"))
    assert facts["fingerprint_of_boards"] == fingerprint(kolams.boards)
    assert (tmp_path / "generated" / "kolams.npz").exists()


def test_the_settings_in_git_belong_to_this_code(tmp_path):
    """Draws all 20,000: the published settings must give the published data."""
    facts = json.loads((DATA / "generator_settings.json").read_text("utf-8"))
    parts = [load(split, tmp_path) for split in ("train", "val", "test")]
    assert [len(part) for part in parts] == [18_000, 1_000, 1_000]
    assert fingerprint(np.concatenate([p.boards for p in parts])) == facts["fingerprint_of_boards"]
    names = [set(codes(part.boards)) for part in parts]
    assert not names[0] & names[2] and not names[0] & names[1]


def test_random_boards_gives_as_many_as_asked():
    assert len(random_boards(700, np.random.default_rng(3))) == 700
