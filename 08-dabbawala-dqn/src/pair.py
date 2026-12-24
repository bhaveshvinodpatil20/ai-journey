"""The stretch goal: two dabbawalas share the tiffins of one day (AI-For-Beginners lesson 23).

Both start at the station. Whoever is free first decides next. There are two ways to share:

- **A split rule:** before they set off, the tiffins are divided. The western half of the homes
  belongs to one, the eastern half to the other. Nobody helps the other one out.
- **Independent DQN:** both may take any tiffin that nobody has claimed. Each decides for himself
  with the same network. To him, the other one is just a part of the city that makes tiffins
  disappear: he doesn't see where his partner is.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from src.dqn import Agent, Learner, QNetwork, Settings, epsilon_at
from src.env import DELIVERED, MAX_TIFFINS, WAITING, Days, Simulator, make_days


def west_and_east(days: Days) -> np.ndarray:
    """(days, 8) true for the half of the tiffins with the western homes."""
    column = np.where(np.arange(MAX_TIFFINS) < days.tiffins[:, None], days.homes % 12, 99)
    place = column.argsort(1, kind="stable").argsort(1, kind="stable")
    return place < (days.tiffins[:, None] + 1) // 2


class Pair:
    """Two simulators of the same days. A tiffin that one claims is gone for the other."""

    def __init__(self, days: Days, split: np.ndarray | None = None):
        self.days = days
        self.both = (Simulator(days), Simulator(days))
        if split is not None:
            self.both[0].status[~split] = DELIVERED
            self.both[1].status[split] = DELIVERED

    @property
    def done(self) -> np.ndarray:
        return self.both[0].done & self.both[1].done

    def turns(self) -> tuple[np.ndarray, np.ndarray]:
        """On which days each of them decides now: he is free first, and something is left."""
        a, b = self.both
        first = ~a.done & (b.done | (a.clock <= b.clock))
        return first, ~first & ~b.done

    def step(self, who: int, tiffin: np.ndarray, active: np.ndarray) -> np.ndarray:
        me, other = self.both[who], self.both[1 - who]
        rows = np.flatnonzero(active)
        claimed = me.status[rows, tiffin[rows]] == WAITING
        other.status[rows[claimed], tiffin[rows[claimed]]] = DELIVERED
        return me.step(tiffin, active)

    @property
    def delivered_at(self) -> np.ndarray:
        return np.fmin(self.both[0].delivered_at, self.both[1].delivered_at)


def play_pair(days: Days, agent, split: np.ndarray | None = None) -> Pair:
    pair = Pair(days, split)
    while not pair.done.all():
        for who, active in enumerate(pair.turns()):
            pair.step(who, agent(pair.both[who]), active)
    return pair


def train_pair(seed: int, start: QNetwork, settings: Settings, device: str = "cpu") -> Agent:
    """Go on training a network that knows how to work alone, now with a partner."""
    torch.manual_seed(seed)
    rng = np.random.default_rng([2025, seed])
    steps = settings.rounds * settings.updates * sum(settings.tiffins)
    learner = Learner(start, settings, steps, seed, device)
    for number in range(settings.rounds):
        tiffins = int(rng.integers(settings.tiffins[0], settings.tiffins[1] + 1))
        monsoon = rng.uniform(*settings.monsoon, settings.days)
        pair = Pair(make_days(settings.days, tiffins, monsoon, rng))
        waiting: list = [None, None]  # the last decision of each, until its result is known
        while True:
            turns = pair.turns()
            for who, me in enumerate(pair.both):
                if waiting[who] is not None:
                    seen, action, reward, open_ = waiting[who]
                    ready = open_ & (turns[who] | me.done)
                    learner.memory.add(
                        seen[ready], action[ready], reward[ready],
                        me.observe()[ready], me.choices[ready],
                    )  # fmt: skip
                    waiting[who] = (seen, action, reward, open_ & ~ready)
            if pair.done.all():
                break
            for who, active in enumerate(turns):
                me = pair.both[who]
                seen = me.observe()
                action = learner.act(seen, me.choices, epsilon_at(number, settings), rng)
                reward = pair.step(who, action, active)
                if waiting[who] is not None:
                    keep = ~active  # still waiting for the result of an earlier decision
                    old_seen, old_action, old_reward, old_open = waiting[who]
                    seen[keep], action[keep], reward[keep] = (
                        old_seen[keep], old_action[keep], old_reward[keep]
                    )  # fmt: skip
                    active = active | old_open
                waiting[who] = (seen, action, reward, active)
            learner.learn()
    return Agent(learner.online.cpu())


SHARED = replace(
    Settings(), double=False, rounds=200, epsilon=(0.3, 0.05), learning_rate=5e-4, tiffins=(4, 8)
)
