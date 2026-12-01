#!/usr/bin/env python3
"""Training stage only of scripts/plot_critical_vs_time.py: build the datasets, fit the models.

For each lattice size N this generates one two-class dataset (same windows, seeds
and lattice as plot_critical_vs_time.py's CONFIG, but ``--n-samples`` total),
splits it 80/20, and fits both the MLP (Paper A Sec. III B 2) and the SVM
(Sec. III B 1) on the identical split. No probe walks are run here.

Saved, keyed by sample count and seed so runs never overwrite each other:
    data/train_sets/N<n>_samples<S>_seed<k>.npz     X, y, control_values, seeds
    data/models/<model>_N<n>_samples<S>_seed<k>.pkl  fitted classifier
    notes/critical_training_samples<S>.json         config + per-size accuracies

    python3 scripts/train_critical_models.py [--n-samples 3000] [--sizes 30 50 80]
"""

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
sys.path.insert(0, str(ROOT / "scripts"))

from data.generate import make_dataset  # noqa: E402
from plot_critical_vs_time import CONFIG, SVM_CONFIG, make_classifier, window_suffix  # noqa: E402

MODELS = ("mlp", "svm")


def tag(n: int, cfg: dict) -> str:
    return f"N{n}_samples{cfg['n_samples']}_seed{cfg['seed']}{window_suffix(cfg)}"


def train_size(n: int, cfg: dict) -> dict:
    t0 = time.time()
    ds = make_dataset(n, cfg["channel"], tuple(cfg["window_delocalized"]),
                      tuple(cfg["window_localized"]), n_samples=cfg["n_samples"],
                      theta_0=cfg["theta_0"], seed=cfg["seed"], parity=cfg["parity"])
    sets = ROOT / "data" / "train_sets"
    sets.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(sets / f"{tag(n, cfg)}.npz", X=ds.X, y=ds.y,
                        control_values=ds.control_values, seeds=ds.seeds)
    t_sim = time.time() - t0

    X_tr, X_te, y_tr, y_te = train_test_split(
        ds.X, ds.y, test_size=cfg["test_size"], random_state=cfg["random_state"], stratify=ds.y)

    rec: dict = {"n": n, "n_train": int(y_tr.size), "n_test": int(y_te.size),
                 "per_class": int(np.sum(ds.y == 0)), "sim_seconds": round(t_sim, 1)}
    models = ROOT / "data" / "models"
    models.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        t1 = time.time()
        clf = make_classifier(dict(cfg, model=model))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(X_tr, y_tr)
        with open(models / f"{model}_{tag(n, cfg)}.pkl", "wb") as fh:
            pickle.dump(clf, fh)
        rec[model] = {"train_accuracy": clf.score(X_tr, y_tr),
                      "test_accuracy": clf.score(X_te, y_te),
                      "n_iter": clf.n_iter,
                      "fit_seconds": round(time.time() - t1, 1)}
    print(f"N={n:5d}  per class={rec['per_class']}  train/test={rec['n_train']}/{rec['n_test']}  "
          f"sim {rec['sim_seconds']}s  " + "  ".join(
              f"{m}: test {rec[m]['test_accuracy']:.4f} iters {rec[m]['n_iter']} "
              f"({rec[m]['fit_seconds']}s)" for m in MODELS), flush=True)
    return rec


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-samples", type=int, default=3000, help="total, split evenly by class")
    p.add_argument("--sizes", type=int, nargs="+", help="lattice half-widths N")
    args = p.parse_args()

    cfg = dict(CONFIG, **SVM_CONFIG, n_samples=args.n_samples)
    if args.sizes:
        cfg["sizes"] = args.sizes

    records = [train_size(n, cfg) for n in cfg["sizes"]]
    out = ROOT / "notes" / f"critical_training_samples{cfg['n_samples']}{window_suffix(cfg)}.json"
    out.write_text(json.dumps({"config": cfg, "records": records}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
