"""Two dabbawalas: every tiffin is delivered once, by one of them."""

import numpy as np

from src.baselines import nearest_stop
from src.dqn import QNetwork, Settings
from src.env import Simulator, day_rewards, make_days, play
from src.pair import play_pair, train_pair, west_and_east


def test_every_tiffin_is_delivered_once():
    days = make_days(30, 7, 0.1, seed=1)
    split = west_and_east(days)
    assert (split.sum(1) == 4).all()
    for division in (None, split):
        pair = play_pair(days, nearest_stop, division)
        by_a, by_b = (np.isfinite(one.delivered_at)[:, :7] for one in pair.both)
        assert (by_a ^ by_b).all()
        if division is not None:
            np.testing.assert_array_equal(by_a, split[:, :7])
        assert np.nanmean(pair.delivered_at) < np.nanmean(play(days, nearest_stop).delivered_at)
        assert day_rewards(pair).shape == (30,)


def test_only_the_active_days_move_on():
    simulator = Simulator(make_days(2, 3, 0.0, seed=2))
    simulator.step([0, 0], np.array([True, False]))
    assert simulator.clock[0] > 0 and simulator.clock[1] == 0


def test_training_with_a_partner_runs():
    tiny = Settings(rounds=8, days=64, updates=1, batch=64, epsilon=(0.3, 0.1))
    agent = train_pair(0, QNetwork(16), tiny)
    assert play_pair(make_days(5, 6, 0.1, seed=3), agent).done.all()
