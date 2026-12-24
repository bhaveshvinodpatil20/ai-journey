"""The baselines: a nearest-stop rule, a genetic algorithm for the whole order, and a Q-table.

An agent is a function: it gets the `Simulator` and answers with a tiffin for each day.
"""

from __future__ import annotations

from collections import defaultdict
from functools import cache

import numpy as np

from src.env import (
    LATE,
    LUNCH,
    MAX_TIFFINS,
    ON_TIME,
    WAITING,
    Days,
    Simulator,
    cell_costs,
    jam_map,
    make_days,
    travel_times,
)


def nearest_stop(simulator: Simulator) -> np.ndarray:
    """Always the stop he can reach fastest right now, with the traffic of this minute."""
    minutes = np.take_along_axis(simulator.minutes_from_here(), simulator.next_stops(), 1)
    return np.where(simulator.choices, minutes, np.iinfo(np.int32).max).argmin(1)


class RandomStop:
    """Any tiffin that still needs him. The floor for every other agent."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, simulator: Simulator) -> np.ndarray:
        return np.where(simulator.choices, self.rng.random(simulator.choices.shape), -1).argmax(1)


# ------------------------------------------------------------------ genetic algorithm


@cache
def usual_traffic() -> np.ndarray:
    """(12, 12) how often each cell lies in a jam, over many days that nobody is tested on."""
    jams = make_days(400, 1, 0.0, seed=123).jams[:, ::5]
    return jam_map(jams.reshape(-1, *jams.shape[2:])).mean(0)


def expected_costs(days: Days) -> np.ndarray:
    """What a planner knows before the day starts: the usual traffic, not today's."""
    if days.traffic == "moving":
        share = np.broadcast_to(usual_traffic(), (len(days), *usual_traffic().shape))
    else:  # jams that never move are known in advance
        share = jam_map(days.jams[:, 0]) * (days.traffic == "still")
    return cell_costs(days.monsoon, share)


def time_matrix(days: Days, costs: np.ndarray, start: np.ndarray) -> np.ndarray:
    """(days, 17, 16) minutes from each home, each office and the start (last) to each stop."""
    stops = np.concatenate([days.homes, days.offices], 1)
    sources = np.concatenate([stops, start[:, None]], 1)
    n, m = sources.shape
    times = travel_times(np.repeat(costs, m, 0), sources.ravel()).reshape(n, m, -1)
    return np.take_along_axis(times, stops[:, None], 2) / 100


def stops_of(orders: np.ndarray) -> np.ndarray:
    """Turn genes into stops: 0 to 7 are the homes, 8 to 15 the offices.

    Every tiffin i has two genes, i and i + 8. Whichever comes **first** is the pick-up, the other
    one the delivery. So any order of genes is a valid round, and no child has to be repaired. A
    tiffin that he already carries has one gene left: the delivery.
    """
    place = np.full((*orders.shape[:-1], 2 * MAX_TIFFINS), -1)
    np.put_along_axis(place, orders, np.arange(orders.shape[-1]), -1)
    partner = (orders + MAX_TIFFINS) % (2 * MAX_TIFFINS)
    second = np.take_along_axis(place, partner, -1) < np.arange(orders.shape[-1])
    return orders % MAX_TIFFINS + MAX_TIFFINS * second


def fitness(orders: np.ndarray, times: np.ndarray, clock: np.ndarray, tiffins: np.ndarray):
    """(days, population) the reward of each order if every leg takes its expected time."""
    stops = stops_of(orders)
    before = np.concatenate([np.full_like(stops[..., :1], 2 * MAX_TIFFINS), stops[..., :-1]], -1)
    day = np.arange(len(orders))[:, None, None]
    arrival = clock[:, None, None] + times[day, before, stops].cumsum(-1)
    points = np.where(arrival <= LUNCH, ON_TIME, LATE) - arrival
    return (points * (stops >= MAX_TIFFINS)).sum(-1) / tiffins[:, None]


def order_crossover(mother: np.ndarray, father: np.ndarray, rng: np.random.Generator):
    """The child keeps a slice of the mother in place, and fills the gaps in the father's order."""
    length = mother.shape[-1]
    here = np.arange(length)
    cuts = np.sort(rng.integers(0, length + 1, (*mother.shape[:-1], 2)), -1)
    kept = (here >= cuts[..., :1]) & (here < cuts[..., 1:])
    place = np.zeros((*mother.shape[:-1], 2 * MAX_TIFFINS), dtype=int)
    np.put_along_axis(place, mother, here, -1)
    taken = np.take_along_axis(kept, np.take_along_axis(place, father, -1), -1)
    gaps = np.argsort(kept, -1, kind="stable")  # the positions to fill come first
    rest = np.take_along_axis(father, np.argsort(taken, -1, kind="stable"), -1)
    filled = here < length - kept.sum(-1, keepdims=True)
    child = np.empty_like(mother)
    np.put_along_axis(child, gaps, np.where(filled, rest, np.take_along_axis(mother, gaps, -1)), -1)
    return child


def swap_mutation(orders: np.ndarray, chance: float, rng: np.random.Generator) -> np.ndarray:
    """With this chance, two genes of an order change places."""
    a, b = rng.integers(0, orders.shape[-1], (2, *orders.shape[:-1], 1))
    b = np.where(rng.random(a.shape) < chance, b, a)
    at_a, at_b = np.take_along_axis(orders, a, -1), np.take_along_axis(orders, b, -1)
    orders = orders.copy()
    np.put_along_axis(orders, a, at_b, -1)
    np.put_along_axis(orders, b, at_a, -1)
    return orders


def evolve(
    simulator: Simulator,
    costs: np.ndarray,
    rng: np.random.Generator,
    population: int = 300,
    generations: int = 150,
    elite: int = 4,
    mutation: float = 0.7,
    tournament: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """The best order of the stops that are left, and the best fitness in each generation.

    Works on many days at once, each with its own population, as long as every day has the same
    number of stops left.
    """
    days = simulator.days
    left = np.concatenate([simulator.status == WAITING, simulator.choices], 1)
    length = left.sum(1)
    if len(set(length)) != 1:
        raise ValueError("every day needs the same number of stops left")
    genes = np.nonzero(left)[1].reshape(len(days), 1, -1)
    orders = rng.permuted(np.repeat(genes, population, 1), axis=-1)
    times = time_matrix(days, costs, simulator.cell)
    score = fitness(orders, times, simulator.clock, days.tiffins)
    history = [score.max(1)]
    day = np.arange(len(days))[:, None]
    for _ in range(generations):
        best = np.argsort(-score, 1)[:, :elite]
        # Tournament: of three random orders, the fittest becomes a parent.
        asked = rng.integers(0, population, (2, len(days), population - elite, tournament))
        winner = score[day[None, :, :, None], asked].argmax(-1)
        parents = np.take_along_axis(asked, winner[..., None], -1)[..., 0]
        children = order_crossover(orders[day, parents[0]], orders[day, parents[1]], rng)
        children = swap_mutation(children, mutation, rng)
        orders = np.concatenate([orders[day, best], children], 1)  # the elite lives on unchanged
        score = fitness(orders, times, simulator.clock, days.tiffins)
        history.append(score.max(1))
    return orders[day[:, 0], score.argmax(1)], np.array(history)


class GeneticPlan:
    """Plans the whole round before he sets off, with the usual traffic, and sticks to it."""

    def __init__(self, seed: int = 0, **settings):
        self.rng, self.settings = np.random.default_rng(seed), settings

    def __call__(self, simulator: Simulator) -> np.ndarray:
        if not simulator.moves.any():
            costs = expected_costs(simulator.days)
            self.plan, self.history = evolve(simulator, costs, self.rng, **self.settings)
            self.next = 0
        tiffin = self.plan[:, self.next] % MAX_TIFFINS
        self.next += 1
        return tiffin


class GeneticReplan:
    """Runs the genetic algorithm again at every stop, with the traffic of this minute."""

    def __init__(self, seed: int = 0, **settings):
        self.rng, self.settings = np.random.default_rng(seed), settings

    def __call__(self, simulator: Simulator) -> np.ndarray:
        plan, _ = evolve(simulator, simulator.costs_now(), self.rng, **self.settings)
        return plan[:, 0] % MAX_TIFFINS


# ----------------------------------------------------------------------- Q-table


class QTable:
    """Tabular Q-learning. A state is everything that decides how the day goes on.

    That is where he stands and what happened to each tiffin. If the addresses change from day to
    day, they belong to the state too, and so do the jams.
    """

    def __init__(self, knows_addresses: bool = False, knows_jams: bool = False, seed: int = 0):
        self.knows_addresses, self.knows_jams = knows_addresses, knows_jams
        self.table: dict[tuple, np.ndarray] = defaultdict(lambda: np.zeros(MAX_TIFFINS))
        self.rng = np.random.default_rng(seed)
        self.asked = self.unknown = 0

    def states(self, simulator: Simulator) -> list[tuple]:
        parts = [simulator.cell[:, None], simulator.status]
        if self.knows_addresses:
            real = np.arange(MAX_TIFFINS) < simulator.days.tiffins[:, None]
            parts += [simulator.days.homes * real, simulator.days.offices * real]
        if self.knows_jams:
            parts.append(simulator.jams_now().reshape(len(simulator.cell), -1))
        return [tuple(row) for row in np.concatenate(parts, 1).tolist()]

    def __call__(self, simulator: Simulator) -> np.ndarray:
        """The best known tiffin. In a state it has never met, it can only guess."""
        answers = np.where(simulator.choices, 0.0, -np.inf)
        for row, state in enumerate(self.states(simulator)):
            known = state in self.table
            self.asked += 1
            self.unknown += not known
            answers[row] += self.table[state] if known else self.rng.random(MAX_TIFFINS)
        return answers.argmax(1)

    def learn(self, days: Days, alpha: float, epsilon: float) -> float:
        """Play some days and update the table after every stop. Returns their mean reward."""
        simulator, total = Simulator(days), 0.0
        states = self.states(simulator)
        while not simulator.done.all():
            values = np.array([self.table[state] for state in states])
            lucky = self.rng.random(len(days)) < epsilon
            values = np.where(lucky[:, None], self.rng.random(values.shape), values)
            tiffins = np.where(simulator.choices, values, -np.inf).argmax(1)
            rewards = simulator.step(tiffins)
            after, left = self.states(simulator), simulator.choices
            for state, tiffin, reward, new, open_ in zip(
                states, tiffins, rewards, after, left, strict=True
            ):
                future = self.table[new][open_].max() if open_.any() else 0.0
                old = self.table[state][tiffin]
                self.table[state][tiffin] = old + alpha * (reward + future - old)
            states, total = after, total + rewards.mean()
        return total


def table_size(tiffins: int, addresses: bool = False, jams: bool = False) -> float:
    """How many states a table needs in the worst case.

    He stands at the station or at one of 2 n stops, and each tiffin is waiting, carried or
    delivered. New addresses every day: 2 n different cells out of all streets. Jams: a middle
    (100 cells) and a direction (4) for each.
    """
    from math import perm

    from src.env import JAMS, SIZE, STREETS

    size = float((2 * tiffins + 1) * 3**tiffins)
    if addresses:
        size *= perm(len(STREETS), 2 * tiffins)
    if jams:
        size *= ((SIZE - 2) ** 2 * 4) ** JAMS
    return size
