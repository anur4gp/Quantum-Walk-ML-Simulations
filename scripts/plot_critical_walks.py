#!/usr/bin/env python3
"""Final-time P(x, t_f) at Delta_theta_c for a few lattices -- visual sanity check.

Reads notes/critical_vs_time_results[_svm][_deloc<high>].json and re-runs the *same*
probe walks (same seeds) that the classifier judged at its Delta_theta_c, so what is
plotted is exactly what set the critical value. ``--at flat`` plots the same walks at
the classifier-free flatness estimate instead. Grey: the individual realizations; black:
their mean. Saves the arrays to data/critical_walks_<model>.npz for checking by hand.

    python3 scripts/plot_critical_walks.py [--model mlp|svm] [--samples 3000] [--deloc 0.01] [--at ml|flat] [--sizes ...] [--overwrite]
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

from plot_critical_vs_time import CONFIG, RESULTS, probe_seeds, window_suffix  # noqa: E402
from qw.observables import probability  # noqa: E402
from qw.walk import lattice_positions, run_walk  # noqa: E402

DEFAULT_SIZES = [30, 100, 300, 500, 1000]
KEYS = {"ml": "delta_theta_c", "flat": "delta_theta_flat"}


def critical_walks(rec: dict, cfg: dict, key: str = "delta_theta_c") -> np.ndarray:
    """``(realizations, sites)`` final P(x) of the probe walks at ``rec[key]``."""
    n, grid = rec["n"], np.asarray(rec["grid"])
    i = int(np.flatnonzero(np.isclose(grid, rec[key]))[0])
    seeds = probe_seeds(n, grid, cfg)
    reps = cfg["probe_realizations"]
    rows = []
    for k in range(i * reps, (i + 1) * reps):
        r = run_walk(n, cfg["channel"], cfg["theta_0"], float(grid[i]),
                     seed=seeds[k], parity=cfg["parity"])
        rows.append(probability(r.psi_plus, r.psi_minus))
    return np.asarray(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=tuple(RESULTS), default="mlp")
    p.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    p.add_argument("--samples", type=int, default=1800,
                   help="training-sample count of the results to read (1800 = original run)")
    p.add_argument("--deloc", type=float, default=CONFIG["window_delocalized"][1],
                   help="upper end of the delocalized window of the results to read")
    p.add_argument("--at", choices=tuple(KEYS), default="ml",
                   help="ml: the classifier's Delta_theta_c; flat: the flatness estimate")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    key = KEYS[args.at]
    results = RESULTS[args.model]
    suffix = ("" if args.samples == 1800 else f"_samples{args.samples}") + \
        window_suffix({"window_delocalized": [0.0, args.deloc]})
    results = results.with_name(f"{results.stem}{suffix}.json")
    data = json.loads(results.read_text())
    cfg = data["config"]
    by_n = {r["n"]: r for r in data["records"]}
    missing = [n for n in args.sizes if n not in by_n or by_n[n].get(key) is None]
    if missing:
        raise SystemExit(f"no {key} recorded for N = {missing}")

    import matplotlib.pyplot as plt

    from plotting.style import CHANNEL_STYLE, save_figure

    style = CHANNEL_STYLE[cfg["channel"]]
    saved: dict[str, np.ndarray] = {}
    fig, axes = plt.subplots(len(args.sizes), 1, figsize=(8, 2.3 * len(args.sizes)))
    for ax, n in zip(np.atleast_1d(axes), args.sizes):
        rec = by_n[n]
        P = critical_walks(rec, cfg, key)
        x = lattice_positions(n, cfg["parity"])
        i = int(np.flatnonzero(np.isclose(rec["grid"], rec[key]))[0])
        saved.update({f"N{n}_x": x, f"N{n}_P": P,
                      f"N{n}_{key}": np.float64(rec[key]),
                      f"N{n}_p_deloc": np.float64(rec["p_deloc"][i])})
        for row in P:
            ax.plot(x, row, color="0.75", linewidth=0.5)
        ax.plot(x, P.mean(axis=0), color="black", linewidth=1.0)
        label = r"$\Delta\theta_c$" if args.at == "ml" else r"$\Delta\theta_{\rm flat}$"
        ax.set_title(f"N = {n}, $t_f$ = {rec['t_f']}:  {label} = {rec[key]:.4f},  "
                     f"mean P(deloc) there = {rec['p_deloc'][i]:.2f}", fontsize=9)
        ax.set_ylabel("P(x)")
    np.atleast_1d(axes)[-1].set_xlabel("x")
    where = r"$\Delta\theta_c$" if args.at == "ml" else "flatness estimate (edge/center = 1)"
    fig.suptitle(f"{args.model.upper()}, {style['label']}: final P(x) at {where} "
                 f"({cfg['probe_realizations']} probe realizations grey, mean black)\n"
                 f"$\\theta_0=\\pi/6$, lattice $x=-N..N$ (no 0), $t_f=N-1$, "
                 f"{cfg['n_samples']} training samples, deloc window {cfg['window_delocalized']}",
                 fontsize=10)
    fig.tight_layout()

    at = "" if args.at == "ml" else "_flat"
    out = ROOT / "data" / f"critical_walks_{args.model}{suffix}{at}.npz"
    if out.exists() and not args.overwrite:
        raise FileExistsError(f"{out} exists; pass --overwrite")
    out.parent.mkdir(exist_ok=True)
    np.savez(out, **saved)
    print(f"saved {out}")
    print(f"saved {save_figure(fig, f'{args.model}_critical_walks{suffix}{at}', overwrite=args.overwrite)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
