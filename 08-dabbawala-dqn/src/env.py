"""One dabbawala, a small Mumbai, and tiffins that must reach their offices before lunch.

The city is a 12 x 12 grid. The Western Line cuts it in two, and only three bridges cross it. Every
tiffin waits at a home and belongs to an office. The dabbawala starts at the station and decides,
at every stop, **which tiffin to take care of next**: fetch it if it still waits at home, hand it
over if he carries it. Then he walks there street by street. He knows his streets, so the way is
not what has to be learned: a navigator picks the fastest way with the traffic of this minute, and
does so again at every corner. All agents use this same navigator. They differ only in the order.

What makes the order hard:

- **Traffic jams move.** Three jams of 3 x 3 cells drive through the city, one cell every 3 minutes.
- **Monsoon.** On a street with potholes he slips with probability p and loses time.
- **Lunch.** Every tiffin should arrive within 60 minutes.

`Days` holds everything that chance decides, drawn in advance. So every agent gets exactly the same
days: the same addresses, jams and slips. `Simulator` plays many days at once, `DabbawalaEnv` is
the Gymnasium environment for one.

The browser runs the same rules (`app/city.js`), and a test compares the two. So all times of the
navigator are whole numbers, in hundredths of a minute.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import gymnasium as gym
import numpy as np

# "." street, "P" street with potholes, "#" railway, "=" bridge, "S" the station, where he starts
CITY = (
    "......#.....",
    "..PP..=...P.",
    "..PP..#..PP.",
    "......#..P..",
    ".P....#.....",
    ".PP...#.....",
    ".....S=..PP.",
    "......#..PP.",
    "...P..#.....",
    "..PPP.#.....",
    "...P..=.PP..",
    "......#.PP..",
)
SIZE = 12
TILES = np.array([list(row) for row in CITY])
STATION = int(np.flatnonzero(TILES == "S")[0])
OPEN = TILES != "#"
POTHOLES = TILES == "P"
STREETS = np.flatnonzero((OPEN & (TILES != "S") & (TILES != "=")).ravel())  # homes and offices

MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))  # up, down, left, right
MAX_TIFFINS = 8
JAMS = 3
JAM_EVERY = 3  # minutes until a jam moves on by one cell
JAM_TURNS = 0.1  # probability that it takes a new direction instead of going straight on
TRAFFIC = ("moving", "still", "none")

LUNCH = 60  # minutes
JAM_DELAY = 4  # extra minutes for a cell inside a jam
SLIP_DELAY = 5  # extra minutes after a slip
ON_TIME, LATE = 20.0, -20.0
DAY_ENDS = 300  # minutes. Nobody gets here, unless he keeps choosing tiffins that are delivered

WAITING, CARRIED, DELIVERED = 0, 1, 2
FAR = 10_000_000  # "no way through", in hundredths of a minute
OBSERVATION = 5 + 4 * JAMS + 9 * MAX_TIFFINS


def reward_table() -> list[tuple[str, str, str]]:
    """(what happens, minutes, reward) with n tiffins that day."""
    return [
        ("Walk one cell", "1", "-1 x the share of tiffins not delivered yet"),
        ("... inside a traffic jam", f"1 + {JAM_DELAY}", "the same for each minute"),
        ("... with potholes, and he slips (probability p)", f"+ {SLIP_DELAY}", "the same"),
        ("Pick up a tiffin", "0", "0"),
        (f"Deliver a tiffin within {LUNCH} minutes", "0", f"+{ON_TIME:.0f} / n"),
        ("Deliver it later", "0", f"{LATE:.0f} / n"),
        ("Choose a tiffin that is already delivered", "1", "as one minute of walking"),
    ]


@dataclass(frozen=True)
class Days:
    """Everything that chance decides, for many days. Cells are numbered row by row, 0 to 143."""

    tiffins: np.ndarray  # (days,) how many
    monsoon: np.ndarray  # (days,) p
    homes: np.ndarray  # (days, 8) cells. Only the first `tiffins` count
    offices: np.ndarray  # (days, 8)
    jams: np.ndarray  # (days, steps, jams, 4): row, column and direction of each jam
    slips: np.ndarray  # (days, moves) he slips on move k if this is below p
    traffic: str = "moving"

    def __len__(self) -> int:
        return len(self.tiffins)

    def __getitem__(self, rows) -> Days:
        rows = np.atleast_1d(np.arange(len(self))[rows])
        names = ("tiffins", "monsoon", "homes", "offices", "jams", "slips")
        return replace(self, **{name: getattr(self, name)[rows] for name in names})


def make_days(
    count: int,
    tiffins: int | np.ndarray,
    monsoon: float | np.ndarray,
    seed: int | np.random.Generator,
    traffic: str = "moving",
) -> Days:
    """The same seed gives the same addresses, jams and slips for any `tiffins` and `monsoon`."""
    if traffic not in TRAFFIC:
        raise ValueError(f"traffic must be one of {TRAFFIC}")
    tiffins = np.broadcast_to(np.asarray(tiffins), count).astype(int)
    monsoon = np.broadcast_to(np.asarray(monsoon, dtype=float), count)
    if tiffins.min() < 1 or tiffins.max() > MAX_TIFFINS:
        raise ValueError(f"tiffins must be 1 to {MAX_TIFFINS}")
    if monsoon.min() < 0 or monsoon.max() > 1:
        raise ValueError("monsoon is a probability, from 0 to 1")
    rng = np.random.default_rng(seed)
    order = rng.random((count, len(STREETS))).argsort(1)[:, : 2 * MAX_TIFFINS]
    stops = STREETS[order]

    steps = DAY_ENDS // JAM_EVERY + 1
    jams = np.zeros((count, steps, JAMS, 4), dtype=np.int8)
    place = rng.integers(1, SIZE - 1, (count, JAMS, 2))  # the middle, so that a jam fits in
    way = np.array(MOVES)[rng.integers(0, 4, (count, JAMS))]
    turns = rng.random((count, steps, JAMS)) < JAM_TURNS
    ways = np.array(MOVES)[rng.integers(0, 4, (count, steps, JAMS))]
    for k in range(steps):
        jams[:, k] = np.concatenate([place, way], -1)
        if traffic == "moving":
            way = np.where(turns[:, k, :, None], ways[:, k], way)
            outside = (place + way < 1) | (place + way > SIZE - 2)
            way = np.where(outside, -way, way)  # at the edge of the city it turns round
            place = place + way
    if traffic != "moving":
        jams[..., 2:] = 0
    slips = rng.random((count, DAY_ENDS), dtype=np.float32)
    homes, offices = stops[:, :MAX_TIFFINS], stops[:, MAX_TIFFINS:]
    return Days(tiffins, monsoon, homes, offices, jams, slips, traffic)


def jam_map(places: np.ndarray) -> np.ndarray:
    """(n, jams, 2 or more) with the middle of each jam -> (n, 12, 12), true inside a jam."""
    grid = np.arange(SIZE)
    in_row = abs(grid - places[:, :, 0, None]) <= 1
    in_column = abs(grid - places[:, :, 1, None]) <= 1
    return (in_row[:, :, :, None] & in_column[:, :, None, :]).any(1)


def cell_costs(monsoon: np.ndarray, jam_share: np.ndarray) -> np.ndarray:
    """What it costs on average to enter each cell, in hundredths of a minute.

    `jam_share` is the map of the jams right now, or how often each cell lies in one.
    """
    wet = np.rint(100 * SLIP_DELAY * np.asarray(monsoon)).astype(np.int32)[:, None, None]
    slow = np.rint(100 * JAM_DELAY * jam_share).astype(np.int32)
    return np.where(OPEN, 100 + slow + wet * POTHOLES, FAR).astype(np.int32)


def travel_times(costs: np.ndarray, cells: np.ndarray, towards: bool = False) -> np.ndarray:
    """The fastest time from one cell to all others, or with `towards` from all others to it.

    `costs` is (n, 12, 12) and `cells` (n,). In each round the known times spread to the four
    neighbours, until nothing gets faster (Bellman-Ford).
    """
    n = len(cells)
    times = np.full((n, SIZE + 2, SIZE + 2), FAR, dtype=np.int32)  # with a border that is closed
    entry = np.full_like(times, FAR)
    entry[:, 1:-1, 1:-1] = costs
    rows, columns = np.divmod(cells, SIZE)
    everyone = np.arange(n)
    times[everyone, rows + 1, columns + 1] = 0
    inside = times[:, 1:-1, 1:-1]
    while True:
        known = times + entry if towards else times
        best = np.minimum(known[:, :-2, 1:-1], known[:, 2:, 1:-1])
        np.minimum(best, known[:, 1:-1, :-2], out=best)
        np.minimum(best, known[:, 1:-1, 2:], out=best)
        if not towards:
            best += costs
        np.minimum(best, inside, out=best)
        if np.array_equal(best, inside):
            return np.minimum(inside, FAR)
        inside[:] = best


class Simulator:
    """Plays many days at once. All arrays have one row for each day."""

    def __init__(self, days: Days):
        self.days = days
        n = len(days)
        self.cell = np.full(n, STATION)
        self.clock = np.zeros(n, dtype=int)
        self.moves = np.zeros(n, dtype=int)
        self.status = np.where(np.arange(MAX_TIFFINS) < days.tiffins[:, None], WAITING, DELIVERED)
        self.delivered_at = np.full((n, MAX_TIFFINS), np.nan)
        self.trail: list[list[tuple[int, int]]] | None = None  # (minute, cell), if wanted

    def record(self) -> Simulator:
        self.trail = [[(0, STATION)] for _ in range(len(self.days))]
        return self

    @property
    def choices(self) -> np.ndarray:
        """(days, 8) which tiffins still need him."""
        return self.status != DELIVERED

    @property
    def done(self) -> np.ndarray:
        return ~self.choices.any(1)

    @property
    def out_of_time(self) -> np.ndarray:
        return self.clock >= DAY_ENDS

    def jams_now(self, rows=slice(None)) -> np.ndarray:
        """(days, jams, 4) row, column and direction of each jam."""
        clock = np.minimum(self.clock[rows], DAY_ENDS)
        return self.days.jams[np.arange(len(self.days))[rows], clock // JAM_EVERY]

    def jam_map_now(self, rows=slice(None)) -> np.ndarray:
        jams = jam_map(self.jams_now(rows))
        return jams if self.days.traffic != "none" else np.zeros_like(jams)

    def costs_now(self, rows=slice(None)) -> np.ndarray:
        """What the navigator sees: the jams of this minute, and the average cost of a slip."""
        return cell_costs(self.days.monsoon[rows], self.jam_map_now(rows))

    def next_stops(self) -> np.ndarray:
        """(days, 8) where each tiffin has to be fetched or handed over next."""
        return np.where(self.status == WAITING, self.days.homes, self.days.offices)

    def step(self, tiffin: np.ndarray, active: np.ndarray | bool = True) -> np.ndarray:
        """Take care of this tiffin next, on every day (or only on the `active` ones)."""
        everyone = np.arange(len(self.days))
        tiffin = np.asarray(tiffin)
        open_share = self.choices.sum(1) / self.days.tiffins
        useful = self.choices[everyone, tiffin] & ~self.out_of_time & active
        start = self.clock.copy()
        self.clock[~useful & ~self.done & active] += 1  # he stands around for a minute
        goal = self.next_stops()[everyone, tiffin]
        self._walk(np.flatnonzero(useful), goal)

        reward = -(self.clock - start) * open_share
        arrived = useful & (self.cell == goal)
        handed_over = arrived & (self.status[everyone, tiffin] == CARRIED)
        self.status[everyone[arrived], tiffin[arrived]] += 1
        self.delivered_at[everyone[handed_over], tiffin[handed_over]] = self.clock[handed_over]
        bonus = np.where(self.clock <= LUNCH, ON_TIME, LATE) / self.days.tiffins
        return reward + handed_over * bonus

    def _walk(self, rows: np.ndarray, goal: np.ndarray) -> None:
        rows = rows[self.cell[rows] != goal[rows]]
        jammed = np.empty((len(self.days), SIZE, SIZE), dtype=bool)
        ways = np.full((len(self.days), SIZE + 2, SIZE + 2), 2 * FAR)
        planned = np.full(len(self.days), -1)
        while len(rows):
            # The ways only change when the jams move.
            period = np.minimum(self.clock[rows], DAY_ENDS) // JAM_EVERY
            old = rows[planned[rows] != period]
            if len(old):
                costs = self.costs_now(old)
                jammed[old] = self.jam_map_now(old)
                ways[old, 1:-1, 1:-1] = travel_times(costs, goal[old], towards=True) + costs
                planned[rows] = period
            r, c = np.divmod(self.cell[rows], SIZE)
            options = np.stack([ways[rows, r + 1 + dr, c + 1 + dc] for dr, dc in MOVES], 1)
            # On equal times the first of up, down, left, right wins.
            move = np.array(MOVES)[options.argmin(1)]
            r, c = r + move[:, 0], c + move[:, 1]
            slip = self.days.slips[rows, self.moves[rows] % DAY_ENDS] < self.days.monsoon[rows]
            self.clock[rows] += (
                1 + JAM_DELAY * jammed[rows, r, c] + SLIP_DELAY * (slip & POTHOLES[r, c])
            )
            self.cell[rows] = r * SIZE + c
            self.moves[rows] += 1
            if self.trail is not None:
                for row in rows:
                    self.trail[row].append((int(self.clock[row]), int(self.cell[row])))
            rows = rows[(self.cell[rows] != goal[rows]) & (self.clock[rows] < DAY_ENDS)]

    def minutes_from_here(self) -> np.ndarray:
        """(days, 144) with the traffic of this minute, in hundredths of a minute."""
        return travel_times(self.costs_now(), self.cell).reshape(len(self.days), -1)

    def observe(self) -> np.ndarray:
        """(days, 89) what an agent sees, scaled to about -1 to 1.

        First 17 numbers about the day: his row and column, the clock, p, the share of tiffins left,
        and for each jam its row, column and direction. Then 9 for each of the 8 tiffins: waiting,
        carried, row and column of the next stop and of the office, the minutes to both with the
        traffic of this minute, and the distance from the home to the office.
        """
        n, last = len(self.days), SIZE - 1
        jams = self.jams_now().astype(np.float32)
        jams[..., :2] /= last
        if self.days.traffic == "none":
            jams[:] = 0
        r, c = np.divmod(self.cell, SIZE)
        day = np.stack(
            [r / last, c / last, self.clock / LUNCH, self.days.monsoon,
             self.choices.sum(1) / MAX_TIFFINS], 1
        )  # fmt: skip

        minutes = self.minutes_from_here() / 2000  # 20 minutes are 1
        stops = self.next_stops()
        (sr, sc), (fr, fc) = np.divmod(stops, SIZE), np.divmod(self.days.offices, SIZE)
        hr, hc = np.divmod(self.days.homes, SIZE)
        each = np.stack(
            [self.status == WAITING, self.status == CARRIED,
             sr / last, sc / last, fr / last, fc / last,
             np.take_along_axis(minutes, stops, 1),
             np.take_along_axis(minutes, self.days.offices, 1),
             (abs(hr - fr) + abs(hc - fc)) / 20], 2
        )  # fmt: skip
        each *= self.choices[:, :, None]  # nothing about tiffins that are done or don't exist
        return np.concatenate(
            [day, jams.reshape(n, -1), each.reshape(n, -1)],
            1,
            dtype=np.float32,
            casting="same_kind",
        )


def play(days: Days, agent) -> Simulator:
    """Let an agent finish all days. It gets the simulator and answers with a tiffin per day."""
    simulator = Simulator(days)
    while not (simulator.done | simulator.out_of_time).all():
        simulator.step(agent(simulator))
    return simulator


def day_rewards(simulator: Simulator) -> np.ndarray:
    """The reward of each finished day: minus the average delivery time, plus or minus 20."""
    n, times = simulator.days.tiffins, simulator.delivered_at
    on_time = (times <= LUNCH).sum(1) / n
    return -np.nansum(times, 1) / n + ON_TIME * on_time + LATE * (1 - on_time)


class DabbawalaEnv(gym.Env):
    """One day as a Gymnasium environment.

    Action: the number of the tiffin to take care of next, 0 to 7. `info["action_mask"]` says which
    ones still need him. Observation: 89 numbers, see `Simulator.observe`.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        tiffins: int = 5,
        monsoon: float = 0.1,
        traffic: str = "moving",
        render_mode: str | None = None,
    ):
        self.settings = {"tiffins": tiffins, "monsoon": monsoon, "traffic": traffic}
        self.render_mode = render_mode
        self.action_space = gym.spaces.Discrete(MAX_TIFFINS)
        self.observation_space = gym.spaces.Box(-20, 20, (OBSERVATION,), np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """`options={"days": days}` plays the first of these days instead of a new one."""
        super().reset(seed=seed)
        days = (options or {}).get("days")
        if days is None:
            days = make_days(1, seed=self.np_random, **self.settings)
        self.simulator = Simulator(days[:1])
        return self.simulator.observe()[0], self._info()

    def step(self, action: int):
        if self.simulator.done[0] or self.simulator.out_of_time[0]:
            raise RuntimeError("the day is over: call reset() first")
        reward = float(self.simulator.step(np.array([action]))[0])
        terminated = bool(self.simulator.done[0])
        truncated = bool(self.simulator.out_of_time[0]) and not terminated
        return self.simulator.observe()[0], reward, terminated, truncated, self._info()

    def _info(self) -> dict:
        s = self.simulator
        return {
            "action_mask": s.choices[0].astype(np.int8),
            "clock": int(s.clock[0]),
            "cell": divmod(int(s.cell[0]), SIZE),
            "delivered_at": np.nan_to_num(s.delivered_at[0], nan=-1),  # -1: not yet
        }

    def render(self) -> str:
        """The city as text: @ the dabbawala, 0-7 a home, a-h its office, * a jam."""
        s = self.simulator
        picture = TILES.copy()
        if s.days.traffic != "none":
            picture[jam_map(s.jams_now())[0] & OPEN] = "*"
        for i in np.flatnonzero(s.choices[0]):
            if s.status[0, i] == WAITING:
                picture[divmod(s.days.homes[0, i], SIZE)] = str(i)
            picture[divmod(s.days.offices[0, i], SIZE)] = "abcdefgh"[i]
        picture[divmod(s.cell[0], SIZE)] = "@"
        return "\n".join(" ".join(row) for row in picture)
