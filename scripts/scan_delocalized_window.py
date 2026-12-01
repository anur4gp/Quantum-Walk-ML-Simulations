#!/usr/bin/env python3
"""Where does the delocalized training window stop being delocalized?

Walks the upper end u of the delocalized window up from 0.01 in small steps and,
at every lattice size of scripts/plot_critical_vs_time.py, runs walks *at* u
(the least delocalized sample the window can draw). Reports the edge-to-center
ratio of the mean final P(x) (src/qw/observables.py; > 1 two-peak, ~ 1 flat,
< 1 dome) and plots the shapes, so the window can be cut a few steps short of
the first u that visibly localizes at the largest N.

Uses its own seed stream (scan_seed), so no training or probe walk is reused.

    python3 scripts/scan_delocalized_window.py [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from plot_critical_vs_time import CONFIG  # noqa: E402
from qw.observables import edge_to_center_ratio, probability  # noqa: E402
from qw.walk import lattice_positions, max_steps, run_walk  # noqa: E402

SCAN: dict = {
    "upper_ends": np.round(np.arange(0.01, 0.0801, 0.005), 4).tolist(),
    "realizations": 10,
    "scan_seed": 2,
    "plot_sizes": [30, 100, 300, 500, 1000],
}
OUT = ROOT / "notes" / "delocalized_window_scan.json"


def mean_final_p(n: int, u: float, cfg: dict) -> np.ndarray:
    ss = np.random.SeedSequence([cfg["scan_seed"], n, int(round(u * 1e4))])
    rows = []
    for s in ss.spawn(cfg["realizations"]):
        r = run_walk(n, cfg["channel"], cfg["theta_0"], u,
                     seed=int(s.generate_state(1)[0]), parity=cfg["parity"])
        rows.append(probability(r.psi_plus, r.psi_minus))
    return np.mean(rows, axis=0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    cfg = dict(CONFIG, **SCAN)

    ratios: dict[int, list[float]] = {}
    shapes: dict[int, dict[float, np.ndarray]] = {}
    for n in cfg["sizes"]:
        x = lattice_positions(n, cfg["parity"])
        front = max_steps(n, cfg["parity"]) * np.cos(cfg["theta_0"])
        ratios[n] = []
        for u in cfg["upper_ends"]:
            P = mean_final_p(n, u, cfg)
            ratios[n].append(float(edge_to_center_ratio(P, x, front)))
            if n in cfg["plot_sizes"]:
                shapes.setdefault(n, {})[u] = P
        print(f"N={n:5d}  " + "  ".join(f"{u:.3f}:{r:5.2f}" for u, r in
                                        zip(cfg["upper_ends"], ratios[n])), flush=True)

    OUT.write_text(json.dumps({"config": cfg, "ratio": {str(n): r for n, r in ratios.items()}},
                              indent=1))
    print(f"saved {OUT}")

    import matplotlib.pyplot as plt

    from plotting.style import save_figure

    us = cfg["upper_ends"]
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(us)))
    fig, axes = plt.subplots(len(cfg["plot_sizes"]) + 1, 1,
                             figsize=(8, 2.3 * (len(cfg["plot_sizes"]) + 1)))
    for ax, n in zip(axes, cfg["plot_sizes"]):
        x = lattice_positions(n, cfg["parity"])
        for c, u in zip(colors, us):
            # Pairs of neighbours summed: removes the parity comb so shapes are readable.
            P = shapes[n][u]
            ax.plot(x[::2], P[::2] + P[1::2], color=c, linewidth=0.8, label=f"{u:.3f}")
        ax.set_title(f"N = {n}, $t_f$ = {max_steps(n, cfg['parity'])}: mean final P(x) "
                     f"at $\\Delta\\theta = u$ ({cfg['realizations']} walks)", fontsize=9)
        ax.set_ylabel("P(x) + P(x+1)")
    axes[0].legend(title="u", fontsize=6, title_fontsize=7, ncol=2, loc="upper center")
    axes[len(cfg["plot_sizes"]) - 1].set_xlabel("x")
    ax = axes[-1]
    for n in cfg["sizes"]:
        ax.plot(us, ratios[n], marker="o", markersize=3, linewidth=0.8,
                color=plt.cm.plasma(np.log(n / 30) / np.log(1000 / 30) * 0.9), label=f"{n}")
    ax.axhline(1.0, color="black", linestyle="dashed", linewidth=0.8)
    ax.set_yscale("log")
    ax.set_xlabel(r"upper end $u$ of the delocalized window ($\Delta\theta$)")
    ax.set_ylabel("edge / center")
    ax.set_title("> 1 two-peak, 1 flat, < 1 central dome", fontsize=9)
    ax.legend(title="N", fontsize=6, title_fontsize=7, ncol=4)
    fig.suptitle("Delocalized-window scan, Jittered, $\\theta_0=\\pi/6$, "
                 "lattice $x=-N..N$ (no 0), $t_f=N-1$", fontsize=10)
    fig.tight_layout()
    print(f"saved {save_figure(fig, 'delocalized_window_scan', overwrite=args.overwrite)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
