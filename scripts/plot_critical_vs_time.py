#!/usr/bin/env python3
"""Critical Delta_theta_c vs final time t_f, one freshly trained classifier per lattice.

For each lattice size N (Paper B lattice: 2N sites, x = -N..N without 0, walk
run to t_f = N - 1 steps; Paper B Sec. II):

    1. one walk per sample, final-time P(x, t_f), discrete random coin
       theta_0 +- Delta_theta (Paper A Sec. II B 1 / Paper B Sec. III A)
    2. label 0 from the two-peak window, label 1 from the one-peak window,
       train Paper A's MLP (Sec. III B 2) or SVM (Sec. III B 1) on an 80/20 split
    3. feed walks at every Delta_theta on a grid over [0, theta_0], average
       P(deloc) over realizations, and read Delta_theta_c with that model's rule:
       MLP -- first grid point with P(deloc) < 0.5 (Sec. III B 2);
       SVM -- point of maximal confusion, P(deloc) closest to 0.5 (Sec. III B 1)

Data, windows, sizes, seeds and probe grid are identical for both models; only
the classifier and the read-off rule change.

Then plot t_f (x axis) vs Delta_theta_c (y axis) on linear axes.

    python3 scripts/plot_critical_vs_time.py [--model mlp|svm] [--sizes 30 50 80] [--overwrite]
"""

# Plotting mean is counterintuitive 
# Pick walks from set of 10 to see
# SVM pays too much attention to zeros in 2 peak dist
# Feed raw realizations before averaging
# Zeros switched between even/odd due to unitary rotation; check averages based on this as well without averaging to see if difference in zeros showing up
# Search for zero values in dataset deteriorate learning process for ML classifiers
# Search for proposed solutions to zeros showing up
# check for python packages that allow for mv-log function to force same # of points and retain shape but not details


from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analysis.critical import first_below_half, max_confusion, sustained_below_half  # noqa: E402
from data.generate import DELOCALIZED, make_dataset  # noqa: E402
from models.mlp import MLPClassifier  # noqa: E402
from models.svm import SVMClassifier  # noqa: E402
from qw.observables import edge_to_center_ratio, probability  # noqa: E402
from qw.operators import THETA_0_DEFAULT as THETA_0  # noqa: E402
from qw.walk import lattice_positions, max_steps, run_walk  # noqa: E402

CONFIG: dict = {
    "channel": "discrete_coin",
    "parity": "even",
    "theta_0": THETA_0,
    "sizes": [30, 40, 50, 60, 80, 100, 120, 150, 200, 250, 300, 400, 500, 600, 800, 1000],
    # Chosen from the shapes: [0, 0.01] stays two-peaked up to N = 1000,
    # [0.42, 0.50] is one central peak from N ~ 100 up and stops short of theta_0.
    # 2026-10-22: widened from [0, 0.01]. scripts/scan_delocalized_window.py shows
    # N = 1000 still two-peaked at 0.03, flat at 0.035-0.04, domed from 0.045;
    # the upper end stops three 0.005 steps short of that.
    "window_delocalized": [0.0, 0.03], #Change training window --> increase to troubleshoot
    "window_localized": [0.42, 0.50], #Try to find a lower bound to check sensitivity of walk (versus near-convergence low amt of change)
    # Note that MLP top 3 still fall within training data set bounds by visual inspection
    "n_samples": 1800,
    "test_size": 0.2,
    "probe_step": 0.0025,
    "probe_realizations": 10,
    "seed": 0,
    "probe_seed": 1,
    "random_state": 0,
    "max_iter": 400,
}

# Paper A, Sec. III B 1; values from configs/svm_discrete_coin.json.
SVM_CONFIG: dict = {
    "svm_alpha": 1e-4,
    "svm_max_iter": 1000,
    "svm_tol": 1e-3,
}

RESULTS = {
    "mlp": ROOT / "notes" / "critical_vs_time_results.json",
    "svm": ROOT / "notes" / "critical_vs_time_results_svm.json",
}
BASELINE_WINDOW = [0.0, 0.01]  # window of the un-suffixed results files above


def window_suffix(cfg: dict) -> str:
    """``""`` for the baseline delocalized window, else ``_deloc<high>``, so runs never collide."""
    w = list(cfg["window_delocalized"])
    return "" if w == BASELINE_WINDOW else f"_deloc{w[1]:g}"


def make_classifier(cfg: dict) -> MLPClassifier | SVMClassifier:
    if cfg["model"] == "svm":
        return SVMClassifier(alpha=cfg["svm_alpha"], max_iter=cfg["svm_max_iter"],
                             tol=cfg["svm_tol"], random_state=cfg["random_state"])
    return MLPClassifier(max_iter=cfg["max_iter"], random_state=cfg["random_state"])


def probe_seeds(n: int, grid: np.ndarray, cfg: dict) -> list[int]:
    """Walk seeds of the probe, grid-major: ``seeds[i * realizations + r]``."""
    ss = np.random.SeedSequence(cfg["probe_seed"] * 1_000_003 + n)
    return [int(s.generate_state(1)[0]) for s in ss.spawn(grid.size * cfg["probe_realizations"])]


def probe_p_deloc(clf: MLPClassifier | SVMClassifier, n: int, grid: np.ndarray,
                  cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Mean P(deloc) over fresh walks at each grid value; seeds never reuse training walks.

    Also returns the edge-to-center ratio of the realization-mean P(x) at each
    grid value -- a classifier-free flatness reading on the very same walks.
    """
    seeds = probe_seeds(n, grid, cfg)
    rows = []
    for k, value in enumerate(np.repeat(grid, cfg["probe_realizations"])):
        r = run_walk(n, cfg["channel"], cfg["theta_0"], float(value),
                     seed=seeds[k], parity=cfg["parity"])
        rows.append(probability(r.psi_plus, r.psi_minus))
    rows = np.asarray(rows)
    p = clf.predict_proba(rows)[:, DELOCALIZED]
    mean_P = rows.reshape(grid.size, cfg["probe_realizations"], -1).mean(axis=1)
    ratio = edge_to_center_ratio(mean_P, lattice_positions(n, cfg["parity"]),
                                 max_steps(n, cfg["parity"]) * np.cos(cfg["theta_0"]))
    return p.reshape(grid.size, cfg["probe_realizations"]).mean(axis=1), ratio


def load_trained(n: int, cfg: dict) -> tuple[MLPClassifier | SVMClassifier, np.ndarray, np.ndarray]:
    """Model and test split saved by scripts/train_critical_models.py."""
    tag = f"N{n}_samples{cfg['n_samples']}_seed{cfg['seed']}{window_suffix(cfg)}"
    with open(ROOT / "data" / "models" / f"{cfg['model']}_{tag}.pkl", "rb") as fh:
        clf = pickle.load(fh)
    ds = np.load(ROOT / "data" / "train_sets" / f"{tag}.npz")
    _, X_te, _, y_te = train_test_split(
        ds["X"], ds["y"], test_size=cfg["test_size"], random_state=cfg["random_state"],
        stratify=ds["y"])
    return clf, X_te, y_te


def run_size(n: int, cfg: dict) -> dict:
    t0 = time.time()
    if cfg.get("from_trained"):
        clf, X_te, y_te = load_trained(n, cfg)
    else:
        ds = make_dataset(n, cfg["channel"], tuple(cfg["window_delocalized"]),
                          tuple(cfg["window_localized"]), n_samples=cfg["n_samples"],
                          theta_0=cfg["theta_0"], seed=cfg["seed"], parity=cfg["parity"])
        X_tr, X_te, y_tr, y_te = train_test_split(
            ds.X, ds.y, test_size=cfg["test_size"], random_state=cfg["random_state"],
            stratify=ds.y)

        clf = make_classifier(cfg)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(X_tr, y_tr)

    grid = np.round(np.arange(0.0, cfg["theta_0"] + 1e-12, cfg["probe_step"]), 6)
    p_deloc, ratio = probe_p_deloc(clf, n, grid, cfg)
    rec = {"n": n, "t_f": max_steps(n, cfg["parity"])}
    if cfg["model"] == "svm":
        # Paper A, Sec. III B 1: maximal confusion. The first-below-0.5 value is
        # kept beside it as a diagnostic only, never as the SVM's Delta_theta_c.
        rec["delta_theta_c"] = max_confusion(grid, p_deloc)
        rec["delta_theta_c_first_below_half"] = first_below_half(grid, p_deloc)
    else:
        rec["delta_theta_c"] = first_below_half(grid, p_deloc)
        rec["delta_theta_c_sustained"] = sustained_below_half(grid, p_deloc)
    # Classifier-free flatness estimate: where the edge/center ratio drops to 1
    # for good. Our criterion, not a Paper A rule; reported beside the ML value.
    rec["delta_theta_flat"] = sustained_below_half(grid, ratio, threshold=1.0)
    rec.update({
        "test_accuracy": clf.score(X_te, y_te),
        "n_iter": clf.n_iter,
        "grid": grid.tolist(),
        "p_deloc": p_deloc.tolist(),
        "edge_center_ratio": ratio.tolist(),
        "seconds": round(time.time() - t0, 1),
    })
    extra = {k: v for k, v in rec.items() if k.startswith("delta_theta_") and k != "delta_theta_c"}
    print(f"N={n:5d}  t_f={rec['t_f']:5d}  dtheta_c={rec['delta_theta_c']}  {extra}  "
          f"test acc={rec['test_accuracy']:.4f}  iters={rec['n_iter']}  {rec['seconds']}s",
          flush=True)
    return rec


def plot(records: list[dict], cfg: dict, overwrite: bool) -> Path:
    import matplotlib.pyplot as plt

    from plotting.style import CHANNEL_STYLE, save_figure

    style = CHANNEL_STYLE[cfg["channel"]]
    t = np.array([r["t_f"] for r in records], dtype=float)
    dc = np.array([np.nan if r["delta_theta_c"] is None else r["delta_theta_c"] for r in records])

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(t, dc, linestyle="none", marker="o", color=style["color"],
            label=f"{cfg['model'].upper()}, {style['label']} ($\\Delta\\theta$)")
    ax.set_xlabel(r"final time $t_f$ (steps)")
    ax.set_ylabel(r"$\Delta\theta_c$")
    ax.set_ylim(bottom=0)
    ax.set_title(r"Critical $\Delta\theta_c$ vs final time $t_f$"
                 f"\n$\\theta_0=\\pi/6$, lattice $x=-N..N$ (no 0), $t_f=N-1$, seed {cfg['seed']}, "
                 f"deloc window {cfg['window_delocalized']}",
                 fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    suffix = (f"_samples{cfg['n_samples']}" if cfg.get("from_trained") else "") + window_suffix(cfg)
    path = save_figure(fig, f"{cfg['model']}_critical_vs_time{suffix}", overwrite=overwrite)
    plt.close(fig)
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=("mlp", "svm"), default="mlp")
    p.add_argument("--sizes", type=int, nargs="+", help="lattice half-widths N")
    p.add_argument("--from-trained", type=int, metavar="N_SAMPLES",
                   help="probe the models scripts/train_critical_models.py saved for this "
                        "sample count instead of training; results and figures get a "
                        "_samples<N> suffix")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    cfg = dict(CONFIG, model=args.model)
    if args.model == "svm":
        cfg.update(SVM_CONFIG)
        del cfg["max_iter"]  # MLP-only
    if args.sizes:
        cfg["sizes"] = args.sizes
    results = RESULTS[args.model]
    if args.from_trained:
        cfg.update(n_samples=args.from_trained, from_trained=True)
        results = results.with_name(f"{results.stem}_samples{args.from_trained}.json")
    results = results.with_name(f"{results.stem}{window_suffix(cfg)}.json")

    records = [run_size(n, cfg) for n in cfg["sizes"]]
    results.write_text(json.dumps({"config": cfg, "records": records}, indent=1))
    print(f"saved {results}")
    print(f"saved {plot(records, cfg, args.overwrite)}")


if __name__ == "__main__":
    main()
