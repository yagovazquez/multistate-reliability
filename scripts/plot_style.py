"""Shared Matplotlib style for the thesis and slide figures."""

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# fontTools warns about the missing date when files are saved without one.
logging.getLogger("fontTools").setLevel(logging.ERROR)

BLUE, ORANGE, GREEN, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"

# One line style per series, so the curves can also be told apart in greyscale.
STYLES = [
    dict(color=BLUE, ls="-"),
    dict(color=ORANGE, ls="--"),
    dict(color=GREEN, ls="-."),
    dict(color=VIOLET, ls=":"),
]


def use_style():
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    })


def save(fig, path, **kwargs):
    """Save without a creation date, so that rebuilding gives the same file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"CreationDate": None} if path.suffix == ".pdf" else None
    fig.savefig(path, metadata=metadata, **kwargs)
    plt.close(fig)
