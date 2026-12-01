#!/usr/bin/env python3
"""Audit (2026-10-22): does Delta_theta_c depend on how the classifiers are built?

At each lattice N given on the command line: one training set (CONFIG windows,
seed 0) and the production probe walks (same seeds, grid cut at 0.30). Every
variant -- MLP random_state 0-4, P_max off, wider / narrower hidden layers, SVM
random_state 0-1 and P_max off -- is trained on the same split and judged on
the same walks. Prints Delta_theta_c, the edge/center ratio of the mean walk
there (1 = flat), test accuracy and the share of saturated per-walk outputs.

    python3 scripts/audit_classifier_variants.py 100 400
"""
import sys, json, time, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from plot_critical_vs_time import CONFIG, probe_seeds
from analysis.critical import first_below_half, max_confusion, sustained_below_half
from data.generate import make_dataset
from models.mlp import MLPClassifier
from models.svm import SVMClassifier
from qw.walk import run_walk, lattice_positions, max_steps
from qw.observables import probability, edge_to_center_ratio
warnings.simplefilter("ignore", ConvergenceWarning)
cfg = dict(CONFIG); R = cfg["probe_realizations"]
out = {}
for n in [int(a) for a in sys.argv[1:]]:
    t0 = time.time()
    ds = make_dataset(n, cfg["channel"], tuple(cfg["window_delocalized"]), tuple(cfg["window_localized"]),
                      n_samples=cfg["n_samples"], theta_0=cfg["theta_0"], seed=cfg["seed"], parity="even")
    Xtr, Xte, ytr, yte = train_test_split(ds.X, ds.y, test_size=0.2, random_state=0, stratify=ds.y)
    full = np.round(np.arange(0.0, cfg["theta_0"] + 1e-12, cfg["probe_step"]), 6)
    seeds = probe_seeds(n, full, cfg)              # identical walks to the production probe
    keep = full <= 0.30
    grid = full[keep]
    rows = []
    for i in np.flatnonzero(keep):
        for k in range(i * R, (i + 1) * R):
            r = run_walk(n, cfg["channel"], cfg["theta_0"], float(full[i]), seed=seeds[k], parity="even")
            rows.append(probability(r.psi_plus, r.psi_minus))
    rows = np.asarray(rows)
    ratio = edge_to_center_ratio(rows.reshape(grid.size, R, -1).mean(1), lattice_positions(n, "even"),
                                 max_steps(n, "even") * np.cos(cfg["theta_0"]))
    print(f"N={n}: probe built in {time.time()-t0:.0f}s; flatness dtheta = {sustained_below_half(grid, ratio, threshold=1.0)}", flush=True)
    variants = {f"MLP rs={s}": dict(kind="mlp", random_state=s) for s in range(5)}
    variants.update({
        "MLP normalize=False": dict(kind="mlp", normalize=False),
        "MLP hidden (1600,800,400,200)": dict(kind="mlp", hidden_layer_sizes=(1600, 800, 400, 200)),
        "MLP hidden (100,50)": dict(kind="mlp", hidden_layer_sizes=(100, 50)),
        "SVM rs=0": dict(kind="svm"), "SVM rs=1": dict(kind="svm", random_state=1),
        "SVM normalize=False": dict(kind="svm", normalize=False),
    })
    out[n] = {}
    for name, v in variants.items():
        v = dict(v); kind = v.pop("kind")
        clf = (MLPClassifier(max_iter=400, **v) if kind == "mlp"
               else SVMClassifier(alpha=1e-4, max_iter=1000, tol=1e-3, **v))
        clf.fit(Xtr, ytr)
        P = clf.predict_proba(rows)[:, 0].reshape(grid.size, R)
        p = P.mean(1)
        dc = first_below_half(grid, p) if kind == "mlp" else max_confusion(grid, p)
        i = int(np.argmin(abs(grid - dc)))
        frac_sure = float(np.mean((P < 0.05) | (P > 0.95)))
        out[n][name] = dict(dc=dc, ec=float(ratio[i]), test=clf.score(Xte, yte), saturated=frac_sure)
        print(f"  {name:<30} dtheta_c={dc:<7} e/c there={ratio[i]:.2f}  test={clf.score(Xte, yte):.4f}  "
              f"outputs saturated (<.05 or >.95): {frac_sure:.0%}", flush=True)
(ROOT / "notes" / "audit_classifier_variants.json").write_text(json.dumps(out, indent=1))
