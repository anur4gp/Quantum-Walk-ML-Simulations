"""Shared figure conventions (CLAUDE.md Sec. 8, "Plotting").

Line styles are keyed by channel and match figures/01_walk_simulations/Randoms_vs__Control.png, so
figures from different runs can be laid side by side.
"""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt

DPI: int = 300  # publication floor

FIGURES_DIR: Path = Path(__file__).resolve().parents[2] / "figures"


class ChannelStyle(TypedDict):
    label: str
    color: str
    linestyle: str


#: ``label`` is the project shorthand of CLAUDE.md Sec. 4, not the formal name.
CHANNEL_STYLE: dict[str, ChannelStyle] = {
    "pure": {"label": "Pure QW", "color": "blue", "linestyle": "solid"},
    "discrete_coin": {"label": "Jittered", "color": "red", "linestyle": "dashed"},
    "continuous_coin": {
        "label": "Uniform Jittered",
        "color": "green",
        "linestyle": "dotted",
    },
    "random_translation": {
        "label": "Random Transform",
        "color": "purple",
        "linestyle": "dashdot",
    },
}


#: Subfolder of ``figures/`` by name, first match wins (see figures/README.md).
#: Unmatched names land in ``figures/`` itself, so nothing is ever lost.
FIGURE_SECTIONS: tuple[tuple[str, str], ...] = (
    ("mlp_critical_vs_time", "04_critical_vs_time/mlp"),
    ("svm_critical_vs_time", "04_critical_vs_time/svm"),
    ("flat_critical_vs_time", "04_critical_vs_time/comparison"),
    ("mlp_critical_comparison", "04_critical_vs_time/comparison"),
    ("mlp_critical_walks", "05_critical_walks/mlp"),
    ("svm_critical_walks", "05_critical_walks/svm"),
    ("delocalized_window", "06_training_windows_and_audit"),
    ("audit_", "06_training_windows_and_audit"),
    ("mlp_evolution", "03_mlp_evolution"),
    ("mlp_stress", "02_classifier_validation"),
    ("classical_walk", "01_walk_simulations"),
    ("Randoms_vs__Control", "01_walk_simulations"),
    ("Pure_Coin_vs__Random_Coin", "01_walk_simulations"),
    ("Total_probabilities", "01_walk_simulations"),
    ("Spin_probabilities", "01_walk_simulations"),
    ("Peak_spin_updown", "01_walk_simulations"),
)


def figure_path(name: str) -> Path:
    """``figures/<section>/<name>.png`` for a known prefix, else ``figures/<name>.png``."""
    for prefix, section in FIGURE_SECTIONS:
        if name.startswith(prefix):
            return FIGURES_DIR / section / f"{name}.png"
    return FIGURES_DIR / f"{name}.png"


def save_figure(fig: plt.Figure, name: str, *, overwrite: bool = False) -> Path:
    """Save to ``figure_path(name)`` at publication DPI, refusing to overwrite."""
    path = figure_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"{path} already exists; pass overwrite=True to replace it"
        )
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    return path
