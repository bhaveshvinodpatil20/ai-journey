"""The genetic algorithm only makes valid rounds and finds good ones, and the Q-table learns."""

from itertools import permutations

import numpy as np

from src.baselines import (
    GeneticPlan,
    GeneticReplan,
    QTable,
    RandomStop,
    evolve,
    expected_costs,
    fitness,
    nearest_stop,
    order_crossover,
    stops_of,
    swap_mutation,
    table_size,
    time_matrix,
)
from src.env import Simulator, day_rewards, make_days, play


def test_children_keep_every_gene_once():
    rng = np.random.default_rng(0)
    mother, father = (rng.permuted(np.tile(np.arange(16), (50, 40, 1)), axis=-1) for _ in range(2))
    child = order_crossover(mother, father, rng)
    np.testing.assert_array_equal(np.sort(child, -1), np.sort(mother, -1))
    from_mother = (child == mother).mean()
    assert 0.3 < from_mother < 0.8  # some of it is the mother's
    np.testing.assert_array_equal(order_crossover(mother, mother, rng), mother)
    mutated = swap_mutation(child, 1.0, rng)
    np.testing.assert_array_equal(np.sort(mutated, -1), np.sort(child, -1))
    assert set((mutated != child).sum(-1).ravel()) <= {0, 2}


def test_order_crossover_by_hand():
    class Cuts:
        def integers(self, *_):
            return np.array([[2, 4]])

    child = order_crossover(np.array([[0, 1, 2, 3, 4]]), np.array([[4, 3, 2, 1, 0]]), Cuts())
    # 2 and 3 stay in place. The gaps get 4, 1, 0: the father's order without 2 and 3.
    assert child.tolist() == [[4, 1, 2, 3, 0]]


def test_pick_up_always_comes_first():
    orders = np.array([[8, 0, 1, 9], [0, 1, 9, 8]])
    assert stops_of(orders).tolist() == [[0, 8, 1, 9], [0, 1, 9, 8]]
    assert stops_of(np.array([[9, 0, 8]])).tolist() == [[9, 0, 8]]  # he carries tiffin 1


def test_ga_finds_the_best_order():
    days = make_days(8, 3, 0.1, seed=1)
    simulator, costs = Simulator(days), expected_costs(days)
    genes = np.array([0, 1, 2, 8, 9, 10])
    every = np.tile(np.array(list(permutations(genes))), (8, 1, 1))
    times = time_matrix(days, costs, simulator.cell)
    best = fitness(every, times, simulator.clock, days.tiffins).max(1)
    _, history = evolve(simulator, costs, np.random.default_rng(0), population=80, generations=40)
    np.testing.assert_allclose(history[-1], best)
    assert (np.diff(history, axis=0) >= 0).all()  # the elite is never lost


def test_fitness_is_the_reward_when_nothing_is_left_to_chance():
    days = make_days(10, 4, 0.0, seed=2, traffic="none")
    agent = GeneticPlan(population=40, generations=10)
    simulator = play(days, agent)
    np.testing.assert_allclose(agent.history[-1], day_rewards(simulator))


def test_all_agents_finish_the_day_and_beat_chance():
    days = make_days(40, 4, 0.1, seed=3)
    floor = day_rewards(play(days, RandomStop())).mean()
    small = {"population": 40, "generations": 20}
    for agent in (nearest_stop, GeneticPlan(**small), GeneticReplan(**small)):
        simulator = play(days, agent)
        assert simulator.done.all()
        assert day_rewards(simulator).mean() > floor + 10


def test_q_table_learns_one_small_day():
    day = make_days(1, 2, 0.0, seed=4, traffic="none")
    table = QTable()
    for k in range(100):
        table.learn(day[[0] * 8], alpha=0.3, epsilon=max(0.05, 1 - k / 50))
    best = GeneticPlan(population=40, generations=20)
    assert day_rewards(play(day, table))[0] == day_rewards(play(day, best))[0]
    assert len(table.table) <= table_size(2)


def test_q_table_explodes():
    assert table_size(2) == 5 * 9
    assert table_size(8) == 17 * 3**8
    assert table_size(3, addresses=True, jams=True) > 1e18
