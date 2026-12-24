"""The rules of the city: the same seed gives the same day, rewards add up, and days end."""

import heapq
from dataclasses import replace

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from src.env import (
    CITY,
    DAY_ENDS,
    DELIVERED,
    FAR,
    JAM_DELAY,
    LUNCH,
    MOVES,
    OBSERVATION,
    OPEN,
    POTHOLES,
    SIZE,
    SLIP_DELAY,
    STATION,
    STREETS,
    DabbawalaEnv,
    Simulator,
    cell_costs,
    jam_map,
    make_days,
    play,
    travel_times,
)


def first_left(simulator):
    """The simplest agent: finish tiffin 0, then tiffin 1, and so on."""
    return simulator.choices.argmax(1)


def cell(row, column):
    return row * SIZE + column


def one_tiffin(home, office, **changes):
    """A dry day without jams and with a single tiffin."""
    day = make_days(1, 1, changes.pop("monsoon", 0.0), seed=0, traffic="none")
    homes, offices = day.homes.copy(), day.offices.copy()
    homes[0, 0], offices[0, 0] = home, office
    return replace(day, homes=homes, offices=offices, **changes)


def test_the_city():
    assert len(CITY) == SIZE and all(len(row) == SIZE for row in CITY)
    costs = cell_costs(np.zeros(1), np.zeros((1, SIZE, SIZE)))
    times = travel_times(costs, np.array([STATION]))
    assert (times[0][OPEN] < FAR).all()  # he can reach every street
    assert (times[0][~OPEN] == FAR).all()


def test_same_seed_same_day():
    a, b, other = (make_days(20, 5, 0.3, seed=s) for s in (7, 7, 8))
    for name in ("homes", "offices", "jams", "slips"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        assert (getattr(a, name) != getattr(other, name)).any()
    x, y = play(a, first_left), play(b, first_left)
    np.testing.assert_array_equal(x.delivered_at, y.delivered_at)


def test_rain_and_tiffins_leave_the_rest_of_the_day_alone():
    a, b = make_days(10, 3, 0.0, seed=1), make_days(10, 8, 0.3, seed=1)
    for name in ("homes", "offices", "jams", "slips"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


def test_environment_repeats_itself():
    def day(seed):
        env, seen, rewards = DabbawalaEnv(tiffins=4, monsoon=0.3), [], []
        observation, info = env.reset(seed=seed)
        over = False
        while not over:
            seen.append(observation)
            action = int(np.flatnonzero(info["action_mask"])[-1])
            observation, reward, terminated, truncated, info = env.step(action)
            rewards.append(reward)
            over = terminated or truncated
        return np.array(seen), rewards

    (a, ra), (b, rb), (c, _) = day(3), day(3), day(4)
    np.testing.assert_array_equal(a, b)
    assert ra == rb
    assert (a != c).any()


def test_gymnasium_accepts_it():
    check_env(DabbawalaEnv(), skip_render_check=True)


def test_addresses_are_different_streets():
    days = make_days(200, 8, 0.1, seed=2)
    stops = np.concatenate([days.homes, days.offices], 1)
    assert np.isin(stops, STREETS).all()
    assert all(len(set(row)) == 16 for row in stops)


def test_jams_move_on_and_stay_in_the_city():
    jams = make_days(50, 3, 0.1, seed=3).jams.astype(int)
    assert jams[..., :2].min() >= 1 and jams[..., :2].max() <= SIZE - 2
    step = np.abs(np.diff(jams[..., :2], axis=1)).sum(-1)
    assert (step == 1).all()
    still = make_days(50, 3, 0.1, seed=3, traffic="still").jams
    assert (still == still[:, :1]).all()


def test_rewards_of_a_dry_day():
    # Station (6, 5) -> home (6, 2): 3 minutes. Home -> office (9, 0): 5 minutes.
    simulator = Simulator(one_tiffin(cell(6, 2), cell(9, 0)))
    assert simulator.step([0]) == -3
    assert simulator.step([0]) == -5 + 20
    assert simulator.delivered_at[0, 0] == 8
    assert simulator.done.all()


def test_everyone_who_waits_counts():
    day = make_days(1, 4, 0.0, seed=5, traffic="none")
    simulator = Simulator(day)
    before = simulator.clock[0]
    reward = simulator.step([2])[0]  # a pick-up: all four still wait for their lunch
    assert reward == -(simulator.clock[0] - before)
    simulator.step([2])
    before = simulator.clock[0]
    assert simulator.step([0])[0] == pytest.approx(-0.75 * (simulator.clock[0] - before))


def test_rewards_of_a_day_are_what_we_report():
    days = make_days(30, 5, 0.3, seed=6)
    simulator, agent, total = Simulator(days), first_left, np.zeros(30)
    while not simulator.done.all():
        total += simulator.step(agent(simulator))
    times = simulator.delivered_at[:, :5]
    on_time = (times <= LUNCH).mean(1)
    np.testing.assert_allclose(total, -times.mean(1) + 20 * on_time - 20 * (1 - on_time))


def test_late_is_late():
    simulator = Simulator(one_tiffin(cell(6, 2), cell(9, 0)))
    simulator.clock[:] = LUNCH - 8
    simulator.step([0])
    assert simulator.step([0]) == -5 + 20  # exactly at lunch is still on time
    simulator = Simulator(one_tiffin(cell(6, 2), cell(9, 0)))
    simulator.clock[:] = LUNCH - 7
    simulator.step([0])
    assert simulator.step([0]) == -5 - 20


def test_he_slips_only_on_potholes_and_only_in_the_rain():
    home, office = cell(1, 2), cell(1, 0)
    assert POTHOLES[1, 2]
    dry = play(one_tiffin(home, office), first_left)
    wet = play(one_tiffin(home, office, monsoon=1.0), first_left)
    assert dry.clock[0] == 8 + 2
    # In the rain he walks 2 minutes round the other potholes, but the home itself has one.
    assert wet.clock[0] == dry.clock[0] + 2 + SLIP_DELAY


def test_a_jam_costs_time():
    home = cell(6, 0)
    day = one_tiffin(home, cell(5, 0))
    jams = np.zeros_like(day.jams)
    jams[..., :2] = [6, 1]  # rows 5 to 7, columns 0 to 2, in front of the home
    clear = Simulator(day)
    clear.step([0])
    jammed = Simulator(replace(day, jams=jams, traffic="still"))
    jammed.step([0])
    assert clear.clock[0] == 5
    assert jammed.clock[0] == 5 + 3 * JAM_DELAY


def test_he_walks_from_street_to_street():
    days = make_days(20, 6, 0.2, seed=8)
    simulator, agent = Simulator(days).record(), first_left
    while not simulator.done.all():
        simulator.step(agent(simulator))
    for trail in simulator.trail:
        minutes, cells = np.array(trail).T
        r, c = np.divmod(cells, SIZE)
        assert OPEN[r, c].all()
        assert (np.abs(np.diff(r)) + np.abs(np.diff(c)) == 1).all()
        assert (np.diff(minutes) >= 1).all()


def test_the_navigator_finds_the_fastest_way():
    days = make_days(5, 3, 0.2, seed=9)
    costs = cell_costs(days.monsoon, jam_map(days.jams[:, 0]))
    ours = travel_times(costs, days.homes[:, 0])
    back = travel_times(costs, days.offices[:, 0], towards=True)
    for day in range(5):
        best, queue = {}, [(0, int(days.homes[day, 0]))]
        while queue:  # Dijkstra, to compare with
            time, here = heapq.heappop(queue)
            if here in best:
                continue
            best[here] = time
            for dr, dc in MOVES:
                r, c = here // SIZE + dr, here % SIZE + dc
                if 0 <= r < SIZE and 0 <= c < SIZE and OPEN[r, c]:
                    heapq.heappush(queue, (time + int(costs[day, r, c]), cell(r, c)))
        for place, time in best.items():
            assert ours[day].flat[place] == time
        assert back[day].flat[days.homes[day, 0]] == best[int(days.offices[day, 0])]


def test_every_day_ends():
    env = DabbawalaEnv(tiffins=3)
    _, info = env.reset(seed=1)
    for decision in range(6):  # three pick-ups and three deliveries
        action = int(np.flatnonzero(info["action_mask"])[0])
        *_, terminated, truncated, info = env.step(action)
        assert terminated == (decision == 5) and not truncated
    assert (info["delivered_at"][:3] > 0).all()
    with pytest.raises(RuntimeError):
        env.step(0)


def test_useless_choices_waste_time_until_the_day_is_cut_off():
    env = DabbawalaEnv(tiffins=3)
    env.reset(seed=1)
    _, reward, terminated, truncated, info = env.step(7)  # there is no tiffin 7
    assert (reward, terminated, truncated, info["clock"]) == (-1.0, False, False, 1)
    while not truncated:
        *_, terminated, truncated, info = env.step(7)
        assert not terminated
    assert info["clock"] == DAY_ENDS


def test_observation():
    days = make_days(40, 3, 0.35, seed=10)
    simulator, agent = Simulator(days), first_left
    while not simulator.done.all():
        seen = simulator.observe()
        assert seen.shape == (40, OBSERVATION) and seen.dtype == np.float32
        assert np.abs(seen).max() < 20
        each = seen[:, 17:].reshape(40, 8, 9)
        assert not each[simulator.status == DELIVERED].any()
        simulator.step(agent(simulator))


def test_picture():
    env = DabbawalaEnv()
    env.reset(seed=0)
    assert "@" in env.render()


@pytest.mark.parametrize("wrong", [{"tiffins": 9}, {"tiffins": 0}, {"monsoon": 1.5}])
def test_wrong_settings(wrong):
    with pytest.raises(ValueError):
        make_days(1, **{"tiffins": 3, "monsoon": 0.1, **wrong}, seed=0)
