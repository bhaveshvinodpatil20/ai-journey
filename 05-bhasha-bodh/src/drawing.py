"""One style for all charts in the notebooks, with a font that knows Devanagari."""

import matplotlib.pyplot as plt
from matplotlib import font_manager

INK, MUTED, GREY = "#191919", "#666666", "#d0d0d0"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
HINDI_FONTS = ("Nirmala UI", "Noto Sans Devanagari", "Lohit Devanagari", "Kohinoor Devanagari")


def use_our_style() -> None:
    known = {font.name for font in font_manager.fontManager.ttflist}
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", *(font for font in HINDI_FONTS if font in known)],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": GREY,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": "#ebebeb",
            "legend.frameon": False,
        }
    )
