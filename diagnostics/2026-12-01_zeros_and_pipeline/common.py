"""Shared helpers for the 2026-12-01 diagnostics. Reuses production config, seeds and models.

Caches simulated arrays under ./cache (diagnostic-only; production data/ is untouched).
"""
import sys, warnings, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
CACHE = HERE / "cache"; CACHE.mkdir(exist_ok=True)

from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
warnings.simplefilter("ignore", ConvergenceWarning)

from plot_critical_vs_time import CONFIG, probe_seeds  # production config + probe seeds
from data.generate import make_dataset
from models.mlp import MLPClassifier
from models.svm import SVMClassifier
from qw.walk import run_walk, lattice_positions, max_steps
from qw.observables import probability, edge_to_center_ratio
from analysis.critical import first_below_half, max_confusion, sustained_below_half

CFG = dict(CONFIG)
R = CFG["probe_realizations"]
FULL_GRID = np.round(np.arange(0.0, CFG["theta_0"] + 1e-12, CFG["probe_step"]), 6)
GRID_MAX = 0.30


def dataset(n, deloc=tuple(CFG["window_delocalized"]), loc=tuple(CFG["window_localized"]),
            n_samples=CFG["n_samples"], seed=CFG["seed"]):
    f = CACHE / f"ds_N{n}_d{deloc[0]:g}-{deloc[1]:g}_l{loc[0]:g}-{loc[1]:g}_s{n_samples}_seed{seed}.npz"
    if f.exists():
        d = np.load(f); return d["X"], d["y"], d["c"]
    t = time.time()
    ds = make_dataset(n, CFG["channel"], deloc, loc, n_samples=n_samples,
                      theta_0=CFG["theta_0"], seed=seed, parity=CFG["parity"])
    np.savez(f, X=ds.X, y=ds.y, c=ds.control_values)
    print(f"  [cache miss] dataset N={n} {time.time()-t:.1f}s", flush=True)
    return ds.X, ds.y, ds.control_values


def split(X, y, extra=None):
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=CFG["test_size"], random_state=CFG["random_state"], stratify=y)
    return tr, te


def probe(n, gmax=GRID_MAX):
    """Raw probe walks identical to production: returns grid (G,), rows (G, R, L)."""
    keep = FULL_GRID <= gmax + 1e-12
    grid = FULL_GRID[keep]
    f = CACHE / f"probe_N{n}_gmax{gmax:g}.npz"
    if f.exists():
        return grid, np.load(f)["P"]
    t = time.time()
    seeds = probe_seeds(n, FULL_GRID, CFG)
    rows = []
    for i in np.flatnonzero(keep):
        for r in range(R):
            w = run_walk(n, CFG["channel"], CFG["theta_0"], float(FULL_GRID[i]),
                         seed=seeds[i * R + r], parity=CFG["parity"])
            rows.append(probability(w.psi_plus, w.psi_minus))
    P = np.asarray(rows).reshape(grid.size, R, -1)
    np.savez(f, P=P)
    print(f"  [cache miss] probe N={n} {time.time()-t:.1f}s", flush=True)
    return grid, P


def flat_value(n, grid, P):
    ratio = edge_to_center_ratio(P.mean(1), lattice_positions(n, CFG["parity"]),
                                 max_steps(n, CFG["parity"]) * np.cos(CFG["theta_0"]))
    return sustained_below_half(grid, ratio, threshold=1.0), ratio


def make(model, random_state=0, **kw):
    if model == "svmconv":  # SGD run to convergence (see d08): tol=None, 3000 epochs
        return SVMClassifier(alpha=1e-4, max_iter=3000, tol=None, random_state=random_state, **kw)
    if model == "svm":
        return SVMClassifier(alpha=1e-4, max_iter=1000, tol=1e-3, random_state=random_state, **kw)
    return MLPClassifier(max_iter=CFG["max_iter"], random_state=random_state, **kw)


def read(model, grid, p):
    return max_confusion(grid, p) if model.startswith("svm") else first_below_half(grid, p)


def fit_alpha(t, dc):
    t, dc = np.asarray(t, float), np.asarray(dc, float)
    ok = np.isfinite(dc) & (dc > 0)
    A = np.vstack([np.log(t[ok]), np.ones(ok.sum())]).T
    coef, res, *_ = np.linalg.lstsq(A, np.log(dc[ok]), rcond=None)
    resid = np.log(dc[ok]) - A @ coef
    s2 = resid @ resid / max(ok.sum() - 2, 1)
    cov = s2 * np.linalg.inv(A.T @ A)
    return -coef[0], np.sqrt(cov[0, 0])
