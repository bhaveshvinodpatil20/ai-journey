"""The page must play a day exactly like the Python code."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.baselines import evolve, expected_costs, fitness, nearest_stop, time_matrix, usual_traffic
from src.env import CITY, JAM_DELAY, SIZE, STREETS, Simulator, make_days

HERE = Path(__file__).parent
USUAL = HERE.parent / "app" / "usual_traffic.json"


def as_json(days):
    names = ("tiffins", "monsoon", "homes", "offices", "jams", "slips")
    return [{n: getattr(days, n)[day].tolist() for n in names} for day in range(len(days))]


def test_page_knows_the_usual_traffic():
    delays = np.rint(100 * JAM_DELAY * usual_traffic()).astype(int)
    assert json.loads(USUAL.read_text()) == delays.ravel().tolist()


@pytest.mark.skipif(not shutil.which("node"), reason="Node is not installed")
def test_browser_and_python_agree(tmp_path):
    rng = np.random.default_rng(0)
    sets = [make_days(5, n, p, seed=n) for n, p in ((3, 0.0), (5, 0.1), (8, 0.3))]
    orders = [
        rng.permuted(np.tile(np.r_[0:n, 8 : 8 + n], (5, 1)), axis=1)
        for n in (days.tiffins[0] for days in sets)
    ]
    asked = {
        "days": [day for days in sets for day in as_json(days)],
        "usual": json.loads(USUAL.read_text()),
        "orders": [row.tolist() for block in orders for row in block],
    }
    (tmp_path / "in.json").write_text(json.dumps(asked), encoding="utf-8")
    command = ["node", HERE / "web_check.mjs", tmp_path / "in.json"]
    done = subprocess.run(command, capture_output=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    web = json.loads(done.stdout)

    assert tuple(web["city"]) == CITY
    assert web["child"] == [4, 1, 2, 3, 0]
    agents = {
        "nearest": nearest_stop,
        "last": lambda s: 7 - s.choices[:, ::-1].argmax(1),
    }
    for name, agent in agents.items():
        for block, days in enumerate(sets):
            simulator, seen = Simulator(days).record(), []
            while not simulator.done.all():
                seen.append(simulator.observe())
                simulator.step(agent(simulator))
            for day in range(5):
                page = web[name][5 * block + day]
                assert page["trail"] == [list(step) for step in simulator.trail[day]]
                n = days.tiffins[day]
                assert page["deliveredAt"][:n] == simulator.delivered_at[day, :n].tolist()
                np.testing.assert_allclose(page["seen"], np.array(seen)[:, day], atol=1e-6)

    for block, days in enumerate(sets):
        simulator, costs = Simulator(days), expected_costs(days)
        times = time_matrix(days, costs, simulator.cell)
        ours = fitness(orders[block][:, None], times, simulator.clock, days.tiffins)[:, 0]
        np.testing.assert_allclose(web["fitness"][5 * block : 5 * block + 5], ours)
        # Other random numbers, but the plans have to be just as good.
        _, history = evolve(simulator, costs, rng)
        plans = [one["fitness"] for one in web["evolved"][5 * block : 5 * block + 5]]
        assert np.mean(plans) == pytest.approx(history[-1].mean(), abs=2.5)

    same, again, other = web["own"]
    assert same == again != other
    stops = same["homes"] + same["offices"]
    assert len(set(stops)) == 16 and set(stops) <= set(STREETS.tolist())
    jams = np.array(same["jams"])[..., :2]
    assert jams.min() >= 1 and jams.max() <= SIZE - 2
    assert (np.abs(np.diff(jams, axis=0)).sum(-1) == 1).all()
