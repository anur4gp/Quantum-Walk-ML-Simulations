#!/usr/bin/env python3
"""Rudimentary CNN playground: top-down (Paper A) vs bottom-up layer widths.

Trains src/models/cnn.py on one lattice with the same data, windows, lattice
and seeds as scripts/plot_critical_vs_time.py, and prints the conv widths,
parameter count, train/test accuracy and fit time. Edit CNN_CONFIG to play.

Test accuracy on the two extreme windows saturates at 1.0 for nearly any
network, so it cannot rank layerings. ``--probe`` also feeds the probe sweep and
reads Delta_theta_c with the CNN rule (first point with P(deloc) < 0.5, Paper A
Sec. III B 3), next to the classifier-free flatness value on the same walks --
that is the number that can tell two layerings apart.

    python3 scripts/train_cnn.py                     # one model, CNN_CONFIG as written
    python3 scripts/train_cnn.py --compare --probe   # top-down vs several bottom-up ladders
    python3 scripts/train_cnn.py --n 300 --layering top_down
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analysis.critical import first_below_half, sustained_below_half  # noqa: E402
from data.generate import make_dataset  # noqa: E402
from models.cnn import CNNClassifier, bottom_up_filters, top_down_filters  # noqa: E402
from plot_critical_vs_time import CONFIG, probe_p_deloc  # noqa: E402

CNN_CONFIG: dict = {
    "n": 100,                  # lattice half-width; t_f = n - 1
    "layering": "bottom_up",   # "top_down" (Paper A) or "bottom_up"
    "n_layers": 4,             # conv layers; Paper A uses 4
    # bottom-up ladder, output (2 nodes) -> top
    "top": 64,
    "schedule": "geometric",   # "geometric" | "linear" | "power"
    "steepness": 2.0,          # only for "power"
    # training
    "epochs": 10,
    "batch_size": 32,
    "learning_rate": 1e-3,
    "dropout": 0.5,
    "final_dropout": 0.2,
    "l2": 0.0,                 # Paper A: 0.01 for random translation only
}

# --compare: Paper A top-down first, then bottom-up ladders of varying top and shape.
COMPARE: list[dict] = [
    {"layering": "top_down"},
    {"layering": "bottom_up", "schedule": "geometric", "top": 32},
    {"layering": "bottom_up", "schedule": "geometric", "top": 64},
    {"layering": "bottom_up", "schedule": "geometric", "top": 256},
    {"layering": "bottom_up", "schedule": "linear", "top": 64},
    {"layering": "bottom_up", "schedule": "power", "top": 64, "steepness": 3.0},
]


def widths(cc: dict, n_sites: int) -> tuple[int, ...]:
    if cc["layering"] == "top_down":
        return top_down_filters(n_sites, cc["n_layers"])
    return bottom_up_filters(cc["n_layers"], cc["top"], schedule=cc["schedule"],
                             steepness=cc["steepness"])


def describe(cc: dict) -> str:
    if cc["layering"] == "top_down":
        return "top-down (Paper A)"
    extra = f", steepness {cc['steepness']}" if cc["schedule"] == "power" else ""
    return f"bottom-up {cc['schedule']} to {cc['top']}{extra}"


def run(cc: dict, split: tuple, probe: bool, cfg: dict) -> dict:
    X_tr, X_te, y_tr, y_te = split
    f = widths(cc, X_tr.shape[1])
    clf = CNNClassifier(filters=f, epochs=cc["epochs"], batch_size=cc["batch_size"],
                        learning_rate=cc["learning_rate"], dropout=cc["dropout"],
                        final_dropout=cc["final_dropout"], l2=cc["l2"],
                        random_state=cfg["random_state"])
    t0 = time.time()
    clf.fit(X_tr, y_tr)
    rec = {"layering": describe(cc), "filters": f, "params": clf.n_params,
           "train": clf.score(X_tr, y_tr), "test": clf.score(X_te, y_te),
           "fit_s": round(time.time() - t0, 1)}
    if probe:
        grid = np.round(np.arange(0.0, cfg["theta_0"] + 1e-12, cfg["probe_step"]), 6)
        p_deloc, ratio = probe_p_deloc(clf, cc["n"], grid, cfg)
        rec["dtheta_c"] = first_below_half(grid, p_deloc)
        rec["dtheta_flat"] = sustained_below_half(grid, ratio, threshold=1.0)
    line = (f"{rec['layering']:<34} filters {str(f):<22} params {rec['params']:>9,}  "
            f"train {rec['train']:.4f}  test {rec['test']:.4f}  {rec['fit_s']}s")
    if probe:
        line += f"  dtheta_c {rec['dtheta_c']}  (flatness {rec['dtheta_flat']})"
    print(line, flush=True)
    return rec


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, help="lattice half-width (overrides CNN_CONFIG)")
    p.add_argument("--layering", choices=("top_down", "bottom_up"))
    p.add_argument("--compare", action="store_true", help="run every entry of COMPARE")
    p.add_argument("--probe", action="store_true", help="also read Delta_theta_c")
    args = p.parse_args()

    cc = dict(CNN_CONFIG, **{k: v for k, v in (("n", args.n), ("layering", args.layering))
                             if v is not None})
    cfg = CONFIG
    print(f"N={cc['n']} (t_f={cc['n'] - 1}), {cfg['n_samples']} samples, windows "
          f"{cfg['window_delocalized']} / {cfg['window_localized']}, seed {cfg['seed']}, "
          f"random_state {cfg['random_state']}", flush=True)
    ds = make_dataset(cc["n"], cfg["channel"], tuple(cfg["window_delocalized"]),
                      tuple(cfg["window_localized"]), n_samples=cfg["n_samples"],
                      theta_0=cfg["theta_0"], seed=cfg["seed"], parity=cfg["parity"])
    split = train_test_split(ds.X, ds.y, test_size=cfg["test_size"],
                             random_state=cfg["random_state"], stratify=ds.y)
    for variant in (COMPARE if args.compare else [{}]):
        run(dict(cc, **variant), split, args.probe, cfg)


if __name__ == "__main__":
    main()
