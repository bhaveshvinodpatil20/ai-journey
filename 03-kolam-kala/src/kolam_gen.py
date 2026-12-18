"""Draws dot-grid kolams by rule. This is our training data, and the rules we judge the models by.

    python -m src.kolam_gen        # 20,000 kolams into data/generated/, about 15 seconds

In a sikku (or kambi) kolam, lines wind around a grid of dots, the pulli. Put a square cell around
every dot. Where two cells touch, there are only two possibilities:

- **open:** two lines cross in the middle of the shared side and go on into the other cell,
- **closed:** the lines turn back and stay around their own dot.

At the outer border the lines always turn back. So no line can ever end: whatever we choose for the
other sides, we get closed loops. A kolam is then just a list of yes or no answers, and we choose
them so that a quarter turn changes nothing.

We keep those answers on a `board` of 13 x 13 cells: dots sit where row and column are even, and the
side between two dots is the cell between them. Turning the kolam is turning the board.
"""

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

DATA = Path(__file__).resolve().parents[1] / "data"
DOTS = 7  # dots in a row
BOARD = 2 * DOTS - 1
SIDE = 64  # pixels
PITCH = 9  # pixels from one dot to the next
FINE = 4  # draw this many times larger, then shrink: smooth edges

# How far a dot may be from the middle, counted in steps along the grid.
SHAPES = {"square": 6, "cut corners": 5, "octagon": 4}


@dataclass(frozen=True)
class GeneratorSettings:
    seed: int = 42
    count: int = 20_000
    val: int = 1_000
    test: int = 1_000
    hang_together: float = 2 / 3  # at least this share of the dots can be reached from the middle
    open_low: float = 0.45  # every kolam draws its own share of open sides from this range
    open_high: float = 0.65
    # How often each shape comes up. There are fewer different octagons, so we ask for fewer.
    shape_shares: tuple[float, ...] = (0.6, 0.35, 0.05)
    turn_back: float = 3.0  # pixels from the dot to a line that turns back
    line_width: float = 1.4
    dot_radius: float = 1.1


# ---------------------------------------------------------------- the rules


def _steps() -> np.ndarray:
    """Steps from the middle dot to every cell of the board, in half dots."""
    away = np.abs(np.arange(BOARD) - (DOTS - 1))
    return away[:, None] + away[None, :]


@cache
def allowed(shape: str) -> tuple[np.ndarray, np.ndarray]:
    """Which cells of the board are dots, and which are sides between two dots of this shape."""
    row, column = np.indices((BOARD, BOARD)) % 2
    inside = _steps() <= 2 * SHAPES[shape]
    dots = inside & (row == 0) & (column == 0)
    wide = np.pad(dots, 1)
    beside = (wide[1:-1, :-2] & wide[1:-1, 2:]) | (wide[:-2, 1:-1] & wide[2:, 1:-1])
    return dots, beside & (row != column)


def four_turns(boards: np.ndarray) -> list[np.ndarray]:
    """The same boards (or images) turned by 0, 90, 180 and 270 degrees."""
    return [np.rot90(boards, k, axes=(1, 2)) for k in range(4)]


def reachable(boards: np.ndarray) -> np.ndarray:
    """The share of the dots you can reach from the middle one by walking through open sides."""
    reached = np.zeros_like(boards)
    reached[:, DOTS - 1, DOTS - 1] = boards[:, DOTS - 1, DOTS - 1]
    while True:
        wide = np.pad(reached, ((0, 0), (1, 1), (1, 1)))
        near = wide[:, :-2, 1:-1] | wide[:, 2:, 1:-1] | wide[:, 1:-1, :-2] | wide[:, 1:-1, 2:]
        more = boards & (reached | near)
        if (more == reached).all():
            return reached[:, ::2, ::2].sum((1, 2)) / boards[:, ::2, ::2].sum((1, 2))
        reached = more


def codes(boards: np.ndarray) -> list[bytes]:
    """One short name per kolam. Turned and mirrored copies of a kolam get the same name."""
    ways = four_turns(boards) + four_turns(boards[:, :, ::-1])
    ways = [np.packbits(w.reshape(-1, BOARD**2), axis=1) for w in ways]
    return [min(row.tobytes() for row in rows) for rows in zip(*ways, strict=True)]


def count_loops(boards: np.ndarray) -> np.ndarray:
    """How many separate lines each kolam has. Traditionally, a single line is the finest.

    Every dot has four quarter lines around it: 0 top right, 1 bottom right, 2 bottom left, 3 top
    left. We only have to say which quarter each one runs into, and then count the closed chains.
    """
    n = len(boards)
    quarter = np.arange(n * DOTS * DOTS * 4).reshape(n, DOTS, DOTS, 4)
    here = boards[:, ::2, ::2]
    right = np.pad(boards[:, ::2, 1::2], ((0, 0), (0, 0), (0, 1)))
    down = np.pad(boards[:, 1::2, ::2], ((0, 0), (0, 1), (0, 0)))
    left, up = np.roll(right, 1, axis=2), np.roll(down, 1, axis=1)

    links = []
    for is_open, a, b in ((up, 3, 0), (right, 0, 1), (down, 1, 2), (left, 2, 3)):
        back = here & ~is_open  # closed: the line turns back around its own dot
        links.append((quarter[..., a][back], quarter[..., b][back]))
    for is_open, axis, pairs in ((right, 2, ((0, 2), (1, 3))), (down, 1, ((1, 3), (2, 0)))):
        for a, b in pairs:  # open: it goes on into the cell on the other side
            other = np.roll(quarter[..., b], -1, axis=axis)
            links.append((quarter[..., a][is_open], other[is_open]))
    a, b = (np.concatenate(side) for side in zip(*links, strict=True))
    graph = coo_matrix((np.ones(len(a), bool), (a, b)), (quarter.size, quarter.size))
    chain = connected_components(graph, directed=False)[1].reshape(n, -1)
    real = np.repeat(here.reshape(n, -1), 4, axis=1)
    return np.array([len(np.unique(c[r])) for c, r in zip(chain, real, strict=True)])


def random_boards(
    n: int, rng: np.random.Generator, s: GeneratorSettings | None = None
) -> np.ndarray:
    """`n` random kolams that follow the rules. The same one can come up twice."""
    s = s or GeneratorSettings()
    cells = np.arange(BOARD**2).reshape(1, BOARD, BOARD)
    first = np.min(four_turns(cells), axis=0).ravel()  # cells that a quarter turn swaps agree
    boards = np.empty((0, BOARD, BOARD), bool)
    while len(boards) < n:
        boards = np.concatenate([boards, _try_boards(2 * n, rng, s, first)])
    return boards[:n]


def _try_boards(n: int, rng: np.random.Generator, s: GeneratorSettings, first: np.ndarray):
    shape = rng.choice(len(SHAPES), size=n, p=s.shape_shares)
    share = rng.uniform(s.open_low, s.open_high, (n, 1))
    luck = rng.random((n, BOARD**2))[:, first]
    dots, sides = (np.stack(kind)[shape] for kind in zip(*map(allowed, SHAPES), strict=True))
    boards = dots | (sides & (luck < share).reshape(n, BOARD, BOARD))
    return boards[reachable(boards) >= s.hang_together]


# -------------------------------------------------------------- the drawing


@cache
def _tiles(turn_back: float, line_width: float, dot_radius: float) -> np.ndarray:
    """The 16 possible cells, by which sides are open: 1 top, 2 right, 4 bottom, 8 left."""
    size = PITCH * FINE
    at = (np.arange(size) + 0.5) / FINE - PITCH / 2
    y, x = np.meshgrid(at, at, indexing="ij")
    t = np.linspace(0, 1, 60)[:, None]

    def top_right(top_open: bool, right_open: bool) -> np.ndarray:
        """The quarter line from the top of a cell to its right side, as a Bezier curve."""
        start = np.array([0, -PITCH / 2 if top_open else -turn_back])
        end = np.array([PITCH / 2 if right_open else turn_back, 0])
        leave = np.array([1, 1]) / 2**0.5 if top_open else np.array([1, 0])
        arrive = np.array([1, 1]) / 2**0.5 if right_open else np.array([0, 1])
        pull = 0.39 * np.linalg.norm(end - start)  # 0.39 turns two closed sides into a circle
        a, b = start + pull * leave, end - pull * arrive
        return (1 - t) ** 3 * start + 3 * (1 - t) ** 2 * t * a + 3 * (1 - t) * t**2 * b + t**3 * end

    tiles = np.zeros((17, size, size), bool)  # the last one stays empty: no dot here
    for kind in range(16):
        tiles[kind] = np.hypot(x, y) <= dot_radius
        for k in range(4):  # the other three quarters are the same curve, turned
            curve = top_right(kind >> k & 1, kind >> (k + 1) % 4 & 1)
            for _ in range(k):
                curve = np.stack([-curve[:, 1], curve[:, 0]], axis=1)
            gap = np.hypot(x[..., None] - curve[:, 0], y[..., None] - curve[:, 1]).min(-1)
            tiles[kind] |= gap <= line_width / 2
    return tiles


def draw(boards: np.ndarray, s: GeneratorSettings | None = None) -> np.ndarray:
    """Boards -> images, 64 x 64, from 0 (floor) to 255 (rice flour)."""
    s = s or GeneratorSettings()
    tiles = _tiles(s.turn_back, s.line_width, s.dot_radius)
    margin = (SIDE - DOTS * PITCH) * FINE // 2
    images = np.empty((len(boards), SIDE, SIDE), np.uint8)
    for start in range(0, len(boards), 500):
        b = np.pad(boards[start : start + 500], ((0, 0), (1, 1), (1, 1))).astype(np.int64)
        dots = b[:, 1:-1:2, 1:-1:2]
        top, bottom = b[:, :-2:2, 1:-1:2], b[:, 2::2, 1:-1:2]
        left, right = b[:, 1:-1:2, :-2:2], b[:, 1:-1:2, 2::2]
        kind = np.where(dots == 1, top + 2 * right + 4 * bottom + 8 * left, 16)
        large = tiles[kind].transpose(0, 1, 3, 2, 4).reshape(len(b), DOTS * PITCH * FINE, -1)
        large = np.pad(large, ((0, 0), (margin, margin), (margin, margin)))
        small = large.reshape(len(b), SIDE, FINE, SIDE, FINE).mean((2, 4))
        images[start : start + 500] = np.rint(small * 255)
    return images


# ----------------------------------------------------------------- the data


@dataclass(frozen=True)
class Kolams:
    images: np.ndarray  # n x 64 x 64, from 0 to 255
    boards: np.ndarray  # n x 13 x 13, yes or no

    def __len__(self) -> int:
        return len(self.images)


def generate(s: GeneratorSettings | None = None) -> Kolams:
    """`count` different kolams. Turned and mirrored copies count as the same one."""
    s = s or GeneratorSettings()
    rng = np.random.default_rng(s.seed)
    kept = {}
    while len(kept) < s.count:
        new = random_boards(4096, rng, s)
        for code, board in zip(codes(new), new, strict=True):
            kept.setdefault(code, board)
    boards = np.stack(list(kept.values())[: s.count])
    return Kolams(draw(boards, s), boards)


def fingerprint(boards: np.ndarray) -> str:
    """Two people who run the generator can compare this to see that they have the same data."""
    return hashlib.sha256(np.packbits(boards).tobytes()).hexdigest()[:16]


def save(kolams: Kolams, s: GeneratorSettings, folder: Path = DATA) -> None:
    """The images go to generated/, which git ignores. The settings are small and go in git."""
    (folder / "generated").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / "generated" / "kolams.npz", images=kolams.images, boards=kolams.boards
    )
    facts = asdict(s) | {
        "image_side": SIDE,
        "dots_per_row": DOTS,
        "pixels_between_dots": PITCH,
        "shapes": list(SHAPES),
        "fingerprint_of_boards": fingerprint(kolams.boards),
    }
    (folder / "generator_settings.json").write_text(json.dumps(facts, indent=2) + "\n", "utf-8")


def load(split: str, folder: Path = DATA) -> Kolams:
    """ "train", "val" or "test". Draws the kolams first if they are not there yet."""
    s = GeneratorSettings()
    path = folder / "generated" / "kolams.npz"
    if not path.exists():
        save(generate(s), s, folder)
    end = {"train": s.count - s.val - s.test, "val": s.count - s.test, "test": s.count}[split]
    start = {"train": 0, "val": end - s.val, "test": end - s.test}[split]
    with np.load(path) as file:
        return Kolams(*(file[name][start:end] for name in ("images", "boards")))


if __name__ == "__main__":
    began = time.perf_counter()
    settings = GeneratorSettings()
    made = generate(settings)
    save(made, settings)
    print(f"{len(made):,} kolams in {time.perf_counter() - began:.0f} s", fingerprint(made.boards))
