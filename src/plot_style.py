"""
Shared chart styling so every EDA figure looks and reads the same way.

Colours were checked with a colour-blindness validator (light background):
  ADENO blue / SQUAMOUS orange          -> pass
  marker positive aqua / negative violet -> pass
Orange and aqua are low-contrast on white, so every chart that uses them also
carries visible text labels and a legend (colour is never the only cue).
"""

import matplotlib

matplotlib.use("Agg")  # render to files; no window needed

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from config import EDA_FIGURES_DIR  # noqa: E402

SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

CLASS_COLORS = {"ADENO": "#257de0", "SQUAMOUS": "#f47230"}
STATUS_COLORS = {"positive": "#00b894", "negative": "#6a4ce2", "missing": "#c2c2c2"}
PRESENT_COLOR = "#4d4d4d"     # "value recorded" in the missingness matrix
SINGLE_SERIES = "#257de0"     # one-series charts

# Diverging map for correlations: blue (negative) -> grey (zero) -> red (positive).
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#1757ac", "#efefef", "#ec4647"])


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "legend.frameon": False,
        "legend.labelcolor": INK_SECONDARY,
        "font.family": "sans-serif",
        "font.size": 10,
    })


def save(fig, filename: str) -> str:
    """Save a figure into the EDA figures folder and close it."""
    EDA_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = EDA_FIGURES_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path.relative_to(EDA_FIGURES_DIR.parent.parent.parent))
