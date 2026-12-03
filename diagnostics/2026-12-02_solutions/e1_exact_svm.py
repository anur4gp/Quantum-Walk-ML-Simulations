"""E1: exact (deterministic) solve of Paper A's SVM objective, all sizes, several window choices.

usage: e1_exact_svm.py WINDOW[,WINDOW...]   (prod, scaled0.3, scaled0.5, narrowdeloc, lowloc)
Read-offs: Paper A max-confusion on the grid, and the interpolated 0.5 crossing.
Probe: production 10 walks (and 30 walks if the extra probes are cached).
"""
import sys, json
import numpy as np
import common2 as k
c = k.c
names = sys.argv[1].split(",")
outf = k.HERE / "e1_results.json"
res = json.load(open(outf)) if outf.exists() else {}
for w in names:
    for variant in ("raw", "bin40"):
        f, norm = k.T[variant]
        rec = {"dc_grid": [], "dc_interp": [], "dc_interp30": [], "saturated": [], "acc": []}
        for n in k.SIZES:
            X, y, tr, te = k.data(w, n)
            m = k.ExactMHSVM(normalize=norm).fit(f(X[tr], n), y[tr])
            grid, P = c.probe(n); G, R, L = P.shape
            pr = m.predict_proba(f(P.reshape(G * R, L), n))[:, 0].reshape(G, R)
            p = pr.mean(1)
            rec["dc_grid"].append(c.max_confusion(grid, p))
            rec["dc_interp"].append(k.crossing(grid, p, first=False))
            ex = c.CACHE / f"probe_N{n}_gmax0.3_pseed2_R20.npz"
            if ex.exists():
                P30 = np.concatenate([P, np.load(ex)["P"]], 1)
                p30 = m.predict_proba(f(P30.reshape(-1, L), n))[:, 0].reshape(G, -1).mean(1)
                rec["dc_interp30"].append(k.crossing(grid, p30, first=False))
            rec["saturated"].append(float(np.mean((pr < 0.02) | (pr > 0.98))))
            rec["acc"].append(m.score(f(X[te], n), y[te]))
        for r in ("dc_grid", "dc_interp", "dc_interp30"):
            if len(rec[r]) == len(k.SIZES) and all(rec[r]):
                a = c.fit_alpha(k.TF, rec[r]); m75 = k.TF >= 75; a75 = c.fit_alpha(k.TF[m75], np.array(rec[r])[m75])
                rec["alpha_" + r] = [round(a[0], 3), round(a[1], 3), round(a75[0], 3), round(a75[1], 3)]
        res[f"{w}:{variant}"] = rec
        print(f"{w:10s} {variant:5s} α(grid)={rec.get('alpha_dc_grid')} α(interp)={rec.get('alpha_dc_interp')} "
              f"α(interp,30 walks)={rec.get('alpha_dc_interp30')}  saturated={np.mean(rec['saturated']):.2f} minacc={min(rec['acc']):.3f}", flush=True)
        json.dump(res, open(outf, "w"), indent=1)
