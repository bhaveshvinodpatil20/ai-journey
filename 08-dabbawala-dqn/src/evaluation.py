"""Every agent on the same test days."""

from __future__ import annotations

import time

import numpy as np
import torch

from src.baselines import GeneticPlan, GeneticReplan, RandomStop, nearest_stop
from src.dqn import Agent
from src.env import DAY_ENDS, LUNCH, Simulator, day_rewards, make_days, play
from src.weights import load

TEST_SEED = 2026  # used nowhere else: not for training, not for our choices
SEEDS = (0, 1, 2)
PLANNERS = ("any stop", "nearest stop", "genetic algorithm", "GA, again at every stop")
NETWORKS = {kind: tuple(f"{kind}, seed {seed}" for seed in SEEDS) for kind in ("DQN", "Double DQN")}
AGENTS = (*PLANNERS, *NETWORKS["DQN"], *NETWORKS["Double DQN"])


class WrongWay(Agent):
    """A network that is told the opposite direction for every jam. Does it care?"""

    def __call__(self, simulator: Simulator) -> np.ndarray:
        seen = torch.from_numpy(simulator.observe())
        for jam in range(3):
            seen[:, 7 + 4 * jam : 9 + 4 * jam] *= -1
        with torch.no_grad():
            values = self.network(seen).numpy()
        return np.where(simulator.choices, values, -np.inf).argmax(1)


def make_agent(name: str):
    if ", seed " in name:
        kind, seed = name.split(", seed ")
        file = "double_dqn" if "Double" in kind else "dqn"
        network = load(f"{file}_seed_{seed}.safetensors")
        return WrongWay(network) if kind.startswith("wrong way") else Agent(network)
    return {
        "any stop": lambda: RandomStop(),
        "nearest stop": lambda: nearest_stop,
        "genetic algorithm": lambda: GeneticPlan(),
        "GA, again at every stop": lambda: GeneticReplan(population=200, generations=80),
    }[name]()


def measure(job: tuple[str, int, float, str], days: int = 500) -> dict[str, np.ndarray]:
    """One agent on the test days with `tiffins`, `monsoon` and `traffic`. One number per day."""
    torch.set_num_threads(1)
    name, tiffins, monsoon, traffic = job
    simulator = play(make_days(days, tiffins, monsoon, TEST_SEED, traffic), make_agent(name))
    # Whoever is still on the way when the day is cut off "delivers" then. Only the blind agent
    # ever needs this.
    times = simulator.delivered_at[:, :tiffins]
    times[np.isnan(times)] = DAY_ENDS
    assert name == "any stop" or simulator.done.all()
    return {
        "average": times.mean(1),
        "on time": (times <= LUNCH).mean(1),
        "last": times.max(1),
        "reward": day_rewards(simulator),
    }


def thinking_times(name: str, tiffins: int, days: int = 10) -> np.ndarray:
    """(days, decisions) milliseconds for each decision, one day at a time, on one CPU thread."""
    torch.set_num_threads(1)
    agent, rows = make_agent(name), []
    every = make_days(days + 1, tiffins, 0.1, seed=55)
    for day in range(days + 1):  # the first one only warms up
        simulator, row = Simulator(every[day]), []
        while not simulator.done.all():
            start = time.perf_counter()
            tiffin = agent(simulator)
            row.append(1000 * (time.perf_counter() - start))
            simulator.step(tiffin)
        rows.append(row)
    return np.array(rows[1:])


def interval(difference: np.ndarray, draws: int = 5000) -> tuple[float, float]:
    """Where 95% of the means fall if we draw the days again at random (bootstrap)."""
    rng = np.random.default_rng(0)
    means = difference[rng.integers(0, len(difference), (draws, len(difference)))].mean(1)
    return tuple(np.quantile(means, [0.025, 0.975]))
