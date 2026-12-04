"""Shared figure style: README-width, 150 dpi, one series hue, recessive grid and axes."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = "#257de0"  # single-series hue
ACCENT = "#f47230"  # second categorical slot, for a highlighted subset / reference line
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"
DPI = 150


def setup_style() -> None:
    """Apply the project-wide matplotlib style."""
    plt.rcParams.update(
        {
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": TEXT_MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "text.color": TEXT,
            "legend.frameon": False,
        }
    )


def save(fig: plt.Figure, path: Path) -> None:
    """Save ``fig`` at 150 dpi and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
