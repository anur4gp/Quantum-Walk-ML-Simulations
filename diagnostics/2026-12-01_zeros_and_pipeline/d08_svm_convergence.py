"""D08: SVM seed dependence -- production SGD (tol=1e-3, stops at ~7 epochs) vs SGD run to convergence.

Same data/windows/probes as production. random_state 0..4. Reports Δθ_c per N per seed, the
seed spread, and α per seed.
"""
import json
import numpy as np
import common as c
from models.svm import SVMClassifier
from d04_representation_sweep import T

sizes = c.CFG["sizes"]; t = np.array(sizes) - 1.0
setups = {
    "default_tol1e-3": dict(alpha=1e-4, max_iter=1000, tol=1e-3),
    "converged_tolNone_3000ep": dict(alpha=1e-4, max_iter=3000, tol=None),
}
res = {}
for name, kw in setups.items():
    for variant in ["raw", "bin40"]:
        f, norm = T[variant]
        dcs = np.full((5, len(sizes)), np.nan); iters = np.zeros((5, len(sizes)))
        for j, n in enumerate(sizes):
            X, y, _ = c.dataset(n); tr, _ = c.split(X, y)
            grid, P = c.probe(n); G, R, L = P.shape
            Pf = f(P.reshape(G * R, L), n); Xf = f(X[tr], n)
            for rs in range(5):
                clf = SVMClassifier(random_state=rs, normalize=norm, **kw); clf.fit(Xf, y[tr])
                dcs[rs, j] = c.read("svm", grid, clf.predict_proba(Pf)[:, 0].reshape(G, R).mean(1))
                iters[rs, j] = clf.n_iter
        alphas = [c.fit_alpha(t, d) for d in dcs]
        key = f"{name}:{variant}"
        res[key] = {"dc": dcs.tolist(), "n_iter_median": float(np.median(iters)),
                    "rel_seed_spread_median": float(np.median(dcs.std(0) / dcs.mean(0))),
                    "alpha_per_seed": [round(a[0], 3) for a in alphas],
                    "alpha_mean_sd": [round(float(np.mean([a[0] for a in alphas])), 3), round(float(np.std([a[0] for a in alphas])), 3)],
                    "alpha_of_seed_mean_dc": [round(x, 3) for x in c.fit_alpha(t, dcs.mean(0))]}
        print(key, {k: v for k, v in res[key].items() if k != "dc"}, flush=True)
json.dump(res, open(c.HERE / "d08_svm_convergence.json", "w"), indent=1)
