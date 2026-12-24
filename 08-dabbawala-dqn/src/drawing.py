"""One style for all charts in the notebooks, and a picture of the city."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from src.env import OPEN, POTHOLES, SIZE, STATION, WAITING, Simulator, jam_map

INK, MUTED, GREY = "#191919", "#666666", "#d0d0d0"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#8b5cf6"
COLORS = {"nearest": ORANGE, "GA": AQUA, "GA, again at every stop": VIOLET, "DQN": BLUE}


def use_our_style() -> None:
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": GREY,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "axes.titlelocation": "left",
            "axes.axisbelow": True,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": "#ebebeb",
            "legend.frameon": False,
        }
    )


def draw_city(ax, simulator: Simulator, day: int = 0, title: str = "", route: bool = False):
    """The city at this minute. Squares are homes, circles their offices, red the jams.

    With `route` it shows the way he took, if the simulator recorded it.
    """
    ground = np.where(OPEN, 0, 2)
    ground[POTHOLES] = 1
    ax.imshow(ground, cmap=ListedColormap(["#f6f4ee", "#cfe3f5", "#8a8a8a"]), vmin=0, vmax=2)
    if simulator.days.traffic != "none" and not route:
        jams = jam_map(simulator.jams_now())[day] & OPEN
        ax.imshow(np.where(jams, 1.0, np.nan), cmap=ListedColormap(["#e5484d"]), alpha=0.35)
    if route:
        cells = np.array([cell for _, cell in simulator.trail[day]])
        r, c = np.divmod(cells, SIZE)
        shift = np.linspace(-0.22, 0.22, len(cells))  # so that a way back stays visible
        ax.plot(c + shift, r + shift, color=BLUE, lw=1.6, alpha=0.8)
    for i in range(simulator.days.tiffins[day]):
        for cells, marker, color in (
            (simulator.days.homes, "s", INK),
            (simulator.days.offices, "o", ORANGE),
        ):
            if marker == "s" and not route and simulator.status[day, i] != WAITING:
                continue
            r, c = divmod(cells[day, i], SIZE)
            ax.plot(c, r, marker, color=color, ms=13)
            ax.text(c, r, str(i + 1), color="white", ha="center", va="center", fontsize=8)
    r, c = divmod(STATION, SIZE)
    ax.plot(c, r, "*", color="#d4a017", ms=17, mec=INK, mew=0.6)
    ax.set(xticks=[], yticks=[], title=title)
    for side in ax.spines.values():
        side.set_visible(False)
