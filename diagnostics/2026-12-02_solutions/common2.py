"""Helpers for the 2026-12-02 solution tests. Builds on ../2026-12-01_zeros_and_pipeline/common.py
(same production config, same cache)."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-01_zeros_and_pipeline"))
import common as c  # noqa: E402
from d04_representation_sweep import T  # noqa: E402  (input representations)
from scipy.optimize import minimize  # noqa: E402

SIZES = c.CFG["sizes"]
TF = np.array(SIZES) - 1.0


def probe_extra(n, probe_seed=2, R=20, gmax=c.GRID_MAX):
    """R further probe walks per grid point, seeds disjoint from production (probe_seed 1)."""
    keep = c.FULL_GRID <= gmax + 1e-12; grid = c.FULL_GRID[keep]
    f = c.CACHE / f"probe_N{n}_gmax{gmax:g}_pseed{probe_seed}_R{R}.npz"
    if f.exists():
        return grid, np.load(f)["P"]
    cfg = dict(c.CFG, probe_seed=probe_seed, probe_realizations=R)
    seeds = c.probe_seeds(n, c.FULL_GRID, cfg)
    rows = []
    for i in np.flatnonzero(keep):
        for r in range(R):
            w = c.run_walk(n, c.CFG["channel"], c.CFG["theta_0"], float(c.FULL_GRID[i]),
                           seed=seeds[i * R + r], parity=c.CFG["parity"])
            rows.append(c.probability(w.psi_plus, w.psi_minus))
    P = np.asarray(rows).reshape(grid.size, R, -1); np.savez(f, P=P)
    return grid, P


def probe_all(n):
    """Production 10 walks + 20 extra = 30 per grid point."""
    g, P1 = c.probe(n); _, P2 = probe_extra(n)
    return g, np.concatenate([P1, P2], axis=1)


class ExactMHSVM:
    """Paper A's linear SVM objective solved exactly (deterministic, no seed):
    min_w,b  mean_i L_mh(y_i (w.x_i + b)) + alpha/2 |w|^2,  y in {-1,+1},
    L_mh(z) = max(0, 1-z)^2 for z >= -1, else -4z   (sklearn's modified_huber + L2, alpha=1e-4).
    Same P_max = 1 preprocessing; predict_proba = sklearn's (clip(s,-1,1)+1)/2."""
    def __init__(self, alpha=1e-4, normalize=True):
        self.alpha, self.normalize = alpha, normalize
    def _prep(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        return X / X.max(1, keepdims=True) if self.normalize else X
    def fit(self, X, y):
        X = self._prep(X); s = np.where(np.asarray(y) == 1, 1.0, -1.0); n, d = X.shape
        def f(v):
            w, b = v[:d], v[d]; z = s * (X @ w + b)
            L = np.where(z >= -1, np.maximum(0, 1 - z) ** 2, -4 * z)
            dL = np.where(z >= -1, -2 * np.maximum(0, 1 - z), -4.0) * s / n
            return L.mean() + 0.5 * self.alpha * w @ w, np.concatenate([X.T @ dL + self.alpha * w, [dL.sum()]])
        r = minimize(f, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 20000, "gtol": 1e-10})
        self.w, self.b, self.converged = r.x[:d], r.x[d], r.success
        return self
    def decision_function(self, X):
        return self._prep(X) @ self.w + self.b
    def predict_proba(self, X):
        p_loc = (np.clip(self.decision_function(X), -1, 1) + 1) / 2
        return np.stack([1 - p_loc, p_loc], 1)
    def score(self, X, y):
        return float(np.mean((self.decision_function(X) > 0).astype(int) == np.asarray(y)))


def crossing(grid, p, first=True):
    """Δθ where mean P(deloc) crosses 0.5, linearly interpolated between grid points.
    first=True: first downward crossing (MLP rule); first=False: the crossing nearest the
    max-confusion point (SVM rule), interpolated so ties/saturation cannot return grid[0]."""
    p = np.asarray(p); below = p < 0.5
    idx = np.flatnonzero(~below[:-1] & below[1:])
    if idx.size == 0:
        return None
    i = idx[0] if first else idx[np.argmin(np.abs(grid[idx] - c.max_confusion(grid, p)))]
    return float(grid[i] + (p[i] - 0.5) / (p[i] - p[i + 1]) * (grid[i + 1] - grid[i]))


def windows(name, n):
    """Named training-window choices. 'prod' = production; 'scaledB' = (t_f/29)^-B scaling of prod;
    'narrowdeloc' and 'lowloc' are fixed alternatives used to test window sensitivity."""
    tf = n - 1
    if name == "prod": return (0.0, 0.03), (0.42, 0.50)
    if name == "narrowdeloc": return (0.0, 0.01), (0.42, 0.50)
    if name == "lowloc": return (0.0, 0.03), (0.30, 0.40)
    if name.startswith("scaled"):
        s = (tf / 29) ** (-float(name[6:]))
        return (0.0, round(0.03 * s, 6)), (round(0.42 * s, 6), round(0.50 * s, 6))
    raise KeyError(name)


def data(name, n):
    d, l = windows(name, n)
    X, y, _ = c.dataset(n, deloc=d, loc=l); tr, te = c.split(X, y)
    return X, y, tr, te
