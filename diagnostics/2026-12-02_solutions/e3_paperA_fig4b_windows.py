"""E3: which training windows reproduce Paper A Fig. 4(b)? (N = 100, SVM: P(deloc) = 1 up to
Δθ ≈ 0.1, maximal confusion at 0.205.) Paper A lattice: odd, t = N = 100. Exact SVM, 600 samples
per window pair (fast scan), probe: 10 walks per grid point, odd lattice."""
import json
import numpy as np
import common2 as k
c = k.c
from data.generate import make_dataset
n = 100; th0 = c.CFG["theta_0"]
grid = np.round(np.arange(0, 0.3001, 0.005), 4)
ss = np.random.SeedSequence(77); seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(grid.size * 10)]
P = np.array([c.probability(*(lambda w: (w.psi_plus, w.psi_minus))(c.run_walk(n, "discrete_coin", th0, float(g), seed=seeds[i * 10 + r], parity="odd")))
              for i, g in enumerate(grid) for r in range(10)]).reshape(grid.size, 10, -1)
out = []
for dhi in (0.01, 0.03, 0.06, 0.10, 0.15):
    for loc in ((0.42, 0.50), (0.30, 0.40), (0.25, 0.35), (0.40, th0)):
        ds = make_dataset(n, "discrete_coin", (0.0, dhi), loc, n_samples=600, seed=0, parity="odd")
        m = k.ExactMHSVM().fit(ds.X, ds.y)
        p = m.predict_proba(P.reshape(-1, P.shape[-1]))[:, 0].reshape(grid.size, 10).mean(1)
        last1 = float(grid[np.flatnonzero(p > 0.97)[-1]]) if (p > 0.97).any() else None
        out.append({"deloc": [0, dhi], "loc": [round(loc[0], 3), round(loc[1], 3)], "dc": k.crossing(grid, p, first=False), "P_deloc~1_up_to": last1})
        print(out[-1], flush=True)
json.dump(out, open(k.HERE / "e3_paperA_fig4b_windows.json", "w"), indent=1)
