"""E2: MLP — L2 strength (Paper A alpha=1e-3 and stronger), seeds 0-2, and a 3-seed ensemble
(average P(deloc) over the 3 networks). usage: e2_mlp_regularization.py VARIANT WINDOW ALPHAS"""
import sys, json, time
import numpy as np
import common2 as k
from models.mlp import MLPClassifier
c = k.c
variant, wname = sys.argv[1], sys.argv[2]
alphas = [float(a) for a in sys.argv[3].split(",")]
f, norm = k.T[variant]
outf = k.HERE / "e2_results.json"
res = json.load(open(outf)) if outf.exists() else {}
for a in alphas:
    key = f"{wname}:{variant}:alpha{a:g}"
    dcs = np.full((3, len(k.SIZES)), np.nan); dce = []; iters = []; sat = []
    t0 = time.time()
    for j, n in enumerate(k.SIZES):
        X, y, tr, te = k.data(wname, n); grid, P = c.probe(n); G, R, L = P.shape
        Pf = f(P.reshape(G * R, L), n); ps = []
        for rs in range(3):
            m = MLPClassifier(alpha=a, max_iter=c.CFG["max_iter"], random_state=rs, normalize=norm)
            m.fit(f(X[tr], n), y[tr]); iters.append(m.n_iter)
            pr = m.predict_proba(Pf)[:, 0].reshape(G, R); ps.append(pr.mean(1))
            sat.append(np.mean((pr < .02) | (pr > .98)))
            d = k.crossing(grid, pr.mean(1)); dcs[rs, j] = np.nan if d is None else d
        d = k.crossing(grid, np.mean(ps, 0)); dce.append(np.nan if d is None else d)
    A = [c.fit_alpha(k.TF, d)[0] for d in dcs]
    ae = c.fit_alpha(k.TF, dce); m75 = k.TF >= 75; ae75 = c.fit_alpha(k.TF[m75], np.array(dce)[m75])
    res[key] = {"dc_per_seed": dcs.tolist(), "dc_ensemble": dce, "alpha_per_seed": np.round(A, 3).tolist(),
                "alpha_ensemble": [round(ae[0], 3), round(ae[1], 3)], "alpha_ensemble_tf75": [round(ae75[0], 3), round(ae75[1], 3)],
                "rel_seed_spread": round(float(np.nanmedian(dcs.std(0) / dcs.mean(0))), 3),
                "saturated": round(float(np.mean(sat)), 3), "max_iter_hits": int(np.sum(np.array(iters) >= c.CFG["max_iter"]))}
    print(key, {kk: v for kk, v in res[key].items() if not kk.startswith("dc")}, f"{time.time()-t0:.0f}s", flush=True)
    json.dump(res, open(outf, "w"), indent=1)
