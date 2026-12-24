"""The network, the replay buffer and the targets do what the notebook says they do."""

import numpy as np
import onnxruntime
import torch

from src.baselines import RandomStop
from src.dqn import (
    DAY,
    Agent,
    QNetwork,
    ReplayBuffer,
    Settings,
    targets,
    train,
)
from src.env import OBSERVATION, Simulator, day_rewards, make_days, play
from src.weights import export_onnx


def test_the_order_of_the_tiffins_makes_no_difference():
    torch.manual_seed(0)
    network = QNetwork(16)
    seen = torch.from_numpy(Simulator(make_days(6, 5, 0.1, seed=0)).observe())
    order = torch.tensor([3, 1, 7, 0, 2, 6, 5, 4])
    each = seen[:, DAY:].reshape(6, 8, -1)[:, order].reshape(6, -1)
    shuffled = torch.cat([seen[:, :DAY], each], 1)
    torch.testing.assert_close(network(seen)[:, order], network(shuffled))


def test_agent_never_chooses_a_delivered_tiffin():
    torch.manual_seed(1)
    simulator = play(make_days(20, 4, 0.2, seed=1), Agent(QNetwork(16)))
    assert simulator.done.all()  # play() would end at 300 minutes otherwise
    assert np.isfinite(simulator.delivered_at[:, :4]).all()


def test_replay_buffer_forgets_the_oldest():
    memory = ReplayBuffer(10, "cpu")
    for k in range(4):
        seen = np.full((4, OBSERVATION), k, dtype=np.float32)
        memory.add(seen, np.zeros(4, int), np.zeros(4), seen, np.ones((4, 8), bool))
    assert memory.count == 16
    assert sorted(memory.seen[:, 0].tolist()) == [1, 1, 2, 2, 2, 2, 3, 3, 3, 3]


def test_double_dqn_lets_one_network_choose_and_the_other_value():
    online = lambda _: torch.tensor([[1.0, 5.0, 9.0], [1.0, 5.0, 9.0]])  # noqa: E731
    target = lambda _: torch.tensor([[4.0, 2.0, 7.0], [4.0, 2.0, 7.0]])  # noqa: E731
    left = torch.tensor([[True, True, False], [False, False, False]])
    reward = torch.tensor([1.0, 1.0])
    plain = targets(online, target, reward, None, left, double=False)
    double = targets(online, target, reward, None, left, double=True)
    assert plain.tolist() == [5.0, 1.0]  # the target network's own favourite is worth 4
    assert double.tolist() == [3.0, 1.0]  # the online network prefers the second: worth 2


def test_training_beats_chance_and_repeats_itself():
    tiny = Settings(rounds=30, days=64, updates=2, batch=128, width=32, check_every=30, explore=0.8)
    a, b = train(0, tiny), train(0, tiny)
    assert [row["reward"] for row in a.log] == [row["reward"] for row in b.log]
    days = make_days(100, 4, 0.1, seed=5)
    floor = day_rewards(play(days, RandomStop())).mean()
    assert day_rewards(play(days, Agent(a.network))).mean() > floor + 10


def test_onnx_gives_the_same_values(tmp_path):
    torch.manual_seed(2)
    network = QNetwork(16)
    session = onnxruntime.InferenceSession(export_onnx(network, tmp_path / "model.onnx"))
    simulator, agent = Simulator(make_days(9, 6, 0.1, seed=6)), RandomStop()
    while not simulator.done.all():
        seen = simulator.observe()
        with torch.no_grad():
            ours = network(torch.from_numpy(seen)).numpy()
        np.testing.assert_allclose(session.run(None, {"seen": seen})[0], ours, atol=1e-5)
        simulator.step(agent(simulator))
