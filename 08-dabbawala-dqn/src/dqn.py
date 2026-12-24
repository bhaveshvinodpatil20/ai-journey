"""Deep Q-learning for the dabbawala: DQN and Double DQN, in PyTorch.

The network reads the 89 numbers of `Simulator.observe` and gives one number for each of the 8
tiffins: the reward it expects for the rest of the day if he takes care of that one next.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from src.env import (
    JAMS,
    MAX_TIFFINS,
    OBSERVATION,
    Days,
    Simulator,
    day_rewards,
    make_days,
    play,
)

DAY = 5 + 4 * JAMS  # the first numbers are about the day, the rest about the tiffins
SCALE = 20.0  # the network learns rewards divided by this, so that its numbers stay small


class QNetwork(nn.Module):
    """Three small MLPs. The same weights look at every tiffin, so their order makes no difference.

    `look` turns each tiffin into `width` numbers, together with the day. The mean and the largest
    of these over all tiffins tell each one about the others. `judge` then gives the value.
    """

    def __init__(self, width: int = 96):
        super().__init__()
        each = (OBSERVATION - DAY) // MAX_TIFFINS
        self.look = nn.Sequential(
            nn.Linear(DAY + each, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU()
        )
        self.judge = nn.Sequential(
            nn.Linear(DAY + 3 * width, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, 1),
        )  # fmt: skip

    def forward(self, seen: torch.Tensor) -> torch.Tensor:
        day = seen[:, None, :DAY].expand(-1, MAX_TIFFINS, -1)
        each = seen[:, DAY:].reshape(seen.shape[0], MAX_TIFFINS, -1)
        real = (each[:, :, :2].sum(2, keepdim=True) > 0).float()  # waiting or carried
        seen_each = self.look(torch.cat([day, each], 2)) * real
        mean = seen_each.sum(1, keepdim=True) / real.sum(1, keepdim=True).clamp(min=1)
        largest = seen_each.amax(1, keepdim=True)
        others = torch.cat([mean, largest], 2).expand(-1, MAX_TIFFINS, -1)
        return self.judge(torch.cat([day, seen_each, others], 2))[:, :, 0]


class PlainNetwork(nn.Module):
    """One ordinary MLP over all 89 numbers, to compare with."""

    def __init__(self, width: int = 96):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(OBSERVATION, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, MAX_TIFFINS),
        )  # fmt: skip

    def forward(self, seen: torch.Tensor) -> torch.Tensor:
        return self.layers(seen)


class Agent:
    """Plays with a network: the tiffin with the highest value, among those that need him."""

    def __init__(self, network: nn.Module):
        self.network = network.eval()
        self.device = next(network.parameters()).device

    @torch.no_grad()
    def values(self, simulator: Simulator) -> np.ndarray:
        seen = torch.from_numpy(simulator.observe()).to(self.device)
        values = self.network(seen).cpu().numpy() * SCALE
        return np.where(simulator.choices, values, -np.inf)

    def __call__(self, simulator: Simulator) -> np.ndarray:
        return self.values(simulator).argmax(1)


class ReplayBuffer:
    """The last `size` decisions, on the training device."""

    def __init__(self, size: int, device: str):
        self.size, self.count, self.device = size, 0, device
        self.seen = torch.zeros(size, OBSERVATION, device=device)
        self.after = torch.zeros(size, OBSERVATION, device=device)
        self.action = torch.zeros(size, dtype=torch.long, device=device)
        self.reward = torch.zeros(size, device=device)
        self.choices = torch.zeros(size, MAX_TIFFINS, dtype=torch.bool, device=device)

    def add(self, seen, action, reward, after, choices) -> None:
        """`choices`: the tiffins that are left afterwards. None left means the day is over."""
        places = torch.arange(self.count, self.count + len(action), device=self.device) % self.size
        for store, new in (
            (self.seen, seen), (self.action, action), (self.reward, reward / SCALE),
            (self.after, after), (self.choices, choices),
        ):  # fmt: skip
            store[places] = torch.as_tensor(new, device=self.device).to(store.dtype)
        self.count += len(action)

    def sample(self, batch: int, generator: torch.Generator) -> tuple[torch.Tensor, ...]:
        full = min(self.count, self.size)
        rows = torch.randint(full, (batch,), generator=generator, device=self.device)
        return (
            self.seen[rows], self.action[rows], self.reward[rows], self.after[rows],
            self.choices[rows],
        )  # fmt: skip


def targets(online, target, reward, after, choices, double: bool) -> torch.Tensor:
    """What Q(s, a) should be: the reward now, plus the value of the best decision after it.

    DQN lets the target network choose that decision **and** value it. Double DQN lets the online
    network choose, and the target network only gives the value.
    """
    with torch.no_grad():
        values = target(after).masked_fill(~choices, -torch.inf)
        chooser = online(after).masked_fill(~choices, -torch.inf) if double else values
        best = values.gather(1, chooser.argmax(1, keepdim=True))[:, 0]
        return reward + torch.where(choices.any(1), best, torch.zeros_like(best))


@dataclass(frozen=True)
class Settings:
    double: bool = True
    rounds: int = 450  # each one plays `days` new days with the same number of tiffins
    days: int = 128
    updates: int = 6  # training steps after each decision (of all these days at once)
    batch: int = 1024
    buffer: int = 400_000
    learning_rate: float = 1e-3
    copy_every: int = 200  # training steps until the target network is renewed
    epsilon: tuple[float, float] = (1.0, 0.05)
    explore: float = 0.5  # the share of the rounds in which epsilon falls
    check_every: int = 25  # rounds
    tiffins: tuple[int, int] = (3, 8)
    monsoon: tuple[float, float] = (0.0, 0.35)
    width: int = 96
    plain: bool = False


@dataclass
class Run:
    network: nn.Module
    seed: int
    settings: Settings
    log: list[dict] = field(default_factory=list)
    seconds: float = 0.0


class Learner:
    """The network that learns, its frozen copy, and the replay buffer."""

    def __init__(self, network: nn.Module, settings: Settings, steps: int, seed: int, device: str):
        self.settings, self.steps = settings, 0
        self.online = network.to(device)
        self.target = copy.deepcopy(self.online)
        self.optimizer = torch.optim.Adam(self.online.parameters(), settings.learning_rate)
        self.schedule = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda k: max(0.05, 1 - k / steps)
        )
        self.memory = ReplayBuffer(settings.buffer, device)
        self.generator = torch.Generator(device).manual_seed(seed)

    @torch.no_grad()
    def act(self, seen: np.ndarray, choices: np.ndarray, epsilon: float, rng) -> np.ndarray:
        """Mostly the best tiffin, and with probability epsilon any other."""
        values = self.online(torch.from_numpy(seen).to(self.memory.device)).cpu().numpy()
        lucky = rng.random(len(seen)) < epsilon
        values = np.where(lucky[:, None], rng.random(values.shape), values)
        return np.where(choices, values, -np.inf).argmax(1)

    def learn(self) -> None:
        if self.memory.count < 5_000:
            return
        for _ in range(self.settings.updates):
            seen, action, reward, after, left = self.memory.sample(
                self.settings.batch, self.generator
            )
            goal = targets(self.online, self.target, reward, after, left, self.settings.double)
            guess = self.online(seen).gather(1, action[:, None])[:, 0]
            loss = nn.functional.smooth_l1_loss(guess, goal)  # Huber
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
            self.optimizer.step()
            self.schedule.step()
            self.steps += 1
            if self.steps % self.settings.copy_every == 0:
                self.target.load_state_dict(self.online.state_dict())


def epsilon_at(number: int, settings: Settings) -> float:
    share = min(1.0, number / (settings.explore * settings.rounds))
    return settings.epsilon[0] + share * (settings.epsilon[1] - settings.epsilon[0])


def check_days(count: int = 60) -> list[Days]:
    """Validation: for our choices and the learning curves, never for training or the test."""
    return [make_days(count, n, p, seed=77) for n in (3, 5, 8) for p in (0.0, 0.1, 0.3)]


def train(seed: int, settings: Settings = Settings(), device: str = "cpu", threads: int = 2) -> Run:
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng([2024, seed])  # its days have nothing to do with the test days
    network = (PlainNetwork if settings.plain else QNetwork)(settings.width)
    steps = settings.rounds * settings.updates * sum(settings.tiffins)
    learner = Learner(network, settings, steps, seed, device)
    run, validation = Run(learner.online, seed, settings), check_days()
    start, decisions = time.perf_counter(), 0

    for number in range(settings.rounds + 1):
        if number % settings.check_every == 0:
            rewards, promised = [], []
            for days in validation:
                promised.append(Agent(learner.online).values(Simulator(days)).max(1))
                rewards.append(day_rewards(play(days, Agent(learner.online))))
            run.log.append(
                {"decisions": decisions, "reward": np.mean(rewards), "promised": np.mean(promised)}
            )
        if number == settings.rounds:
            break
        low, high = settings.tiffins
        tiffins = int(rng.integers(low, high + 1))
        monsoon = rng.uniform(*settings.monsoon, settings.days)
        simulator = Simulator(make_days(settings.days, tiffins, monsoon, rng))
        seen = simulator.observe()
        while not simulator.done.all():
            action = learner.act(seen, simulator.choices, epsilon_at(number, settings), rng)
            reward = simulator.step(action)
            after = simulator.observe()
            learner.memory.add(seen, action, reward, after, simulator.choices)
            seen, decisions = after, decisions + settings.days
            learner.learn()
    run.seconds = time.perf_counter() - start
    run.network = learner.online.cpu()
    return run
