"""The comparison itself: same days for everyone, and honest brackets."""

import numpy as np
import torch

from src.dqn import QNetwork
from src.env import Simulator, make_days
from src.evaluation import WrongWay, interval, measure


def test_everyone_gets_the_same_days():
    a, b = (measure(("nearest stop", 4, 0.1, "moving"), days=20) for _ in range(2))
    np.testing.assert_array_equal(a["average"], b["average"])
    blind = measure(("any stop", 4, 0.1, "moving"), days=20)
    assert blind["average"].mean() > a["average"].mean()
    assert (a["last"] >= a["average"]).all()


def test_brackets():
    noise = np.random.default_rng(0).normal(0, 1, 500)
    low, high = interval(noise + 0.5)
    assert 0 < low < (noise + 0.5).mean() < high < 1


def test_wrong_way_only_turns_the_jams_round():
    class Spy(QNetwork):
        def forward(self, seen):
            self.seen = seen.clone()
            return super().forward(seen)

    torch.manual_seed(0)
    spy, simulator = Spy(16), Simulator(make_days(3, 4, 0.1, seed=0))
    WrongWay(spy)(simulator)
    changed = np.flatnonzero((spy.seen.numpy() != simulator.observe()).any(0))
    assert set(changed) <= {7, 8, 11, 12, 15, 16} and len(changed) > 0
    ways = simulator.jams_now()[..., 2:].reshape(3, -1)
    np.testing.assert_array_equal(spy.seen.numpy()[:, [7, 8, 11, 12, 15, 16]], -ways)
