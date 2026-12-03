"""D04: same data, same windows, same seeds -- only the input representation changes.

Variants (applied identically to training and probe walks):
  raw         production: P(x) -> P/P_max (inside the classifier)
  sublattice  keep one of the two duplicate sublattices (removes the even-lattice redundancy)
  smooth      moving average over t_f/15 sites, then P/P_max   ("retain shape, not details")
  bin20/bin40 fixed number of points: mass in M equal bins of u = x/N via the interpolated CDF,
              then P/P_max  (same # of inputs at every N)
  lograw      log10(P/P_max) clipped at -12  (makes the near-zero tails into large features)
  logbin40    log10 of bin40, clipped at -12
  avg10       production model, but the 10 probe walks are averaged *before* classification

Output: Δθ_c per N per (model, variant), flatness, α over all sizes and over t_f >= 75.
"""
import sys, json, time
import numpy as np
from scipy.ndimage import uniform_filter1d
import common as c

def bins(P, n, M):
    x = c.lattice_positions(n, "even") / n
    edges = np.concatenate([[-1 - 1e-9], (x[:-1] + x[1:]) / 2, [1 + 1e-9]])
    cdf = np.concatenate([np.zeros(P.shape[:-1] + (1,)), np.cumsum(P, -1)], -1)
    u = np.linspace(-1, 1, M + 1)
    Cu = np.stack([np.interp(u, edges, row) for row in cdf.reshape(-1, cdf.shape[-1])])
    return np.diff(Cu, axis=-1).reshape(P.shape[:-1] + (M,))

def logp(P):
    return np.log10(np.clip(P / P.max(-1, keepdims=True), 1e-12, None))

T = {
    "raw": (lambda P, n: P, True),
    "sublattice": (lambda P, n: P[..., ::2], True),
    "smooth": (lambda P, n: uniform_filter1d(P, size=max(5, round((n - 1) / 15)), axis=-1, mode="constant"), True),
    "bin20": (lambda P, n: bins(P, n, 20), True),
    "bin40": (lambda P, n: bins(P, n, 40), True),
    "lograw": (lambda P, n: logp(P), False),
    "logbin40": (lambda P, n: logp(bins(P, n, 40)), False),
}


def main():
    variants = sys.argv[1].split(",") if len(sys.argv) > 1 else list(T) + ["avg10"]
    models = sys.argv[2].split(",") if len(sys.argv) > 2 else ["svm", "mlp"]
    rs = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    sizes = c.CFG["sizes"]
    outf = c.HERE / f"d04_results_rs{rs}.json"
    res = json.load(open(outf)) if outf.exists() else {}
    for n in sizes:
        X, y, _ = c.dataset(n); tr, te = c.split(X, y)
        grid, P = c.probe(n); G, R, L = P.shape
        flat, _ = c.flat_value(n, grid, P)
        res.setdefault("flat", {})[str(n)] = flat
        for model in models:
            for v in variants:
                key = f"{model}:{v}"
                if str(n) in res.get(key, {}): continue
                t0 = time.time()
                if v == "avg10":
                    clf = c.make(model, random_state=rs); clf.fit(X[tr], y[tr])
                    p = clf.predict_proba(P.mean(1))[:, 0]
                    acc = clf.score(X[te], y[te])
                else:
                    f, norm = T[v]
                    clf = c.make(model, random_state=rs, normalize=norm)
                    clf.fit(f(X[tr], n), y[tr])
                    p = clf.predict_proba(f(P.reshape(G * R, L), n))[:, 0].reshape(G, R).mean(1)
                    acc = clf.score(f(X[te], n), y[te])
                dc = c.read(model, grid, p)
                res.setdefault(key, {})[str(n)] = {"dc": dc, "acc": acc, "p": np.round(p, 4).tolist()}
                print(f"N={n:5d} {key:16s} dc={dc}  flat={flat}  acc={acc:.3f}  {time.time()-t0:.1f}s", flush=True)
                json.dump(res, open(outf, "w"))
    res["grid"] = c.probe(30)[0].tolist()
    # alpha fits
    summary = {}
    for key, d in res.items():
        if ":" not in key: continue
        ns = [n for n in sizes if str(n) in d and d[str(n)]["dc"]]
        t = np.array(ns) - 1.0; dc = np.array([d[str(n)]["dc"] for n in ns])
        a_all = c.fit_alpha(t, dc); m = t >= 75; a_75 = c.fit_alpha(t[m], dc[m]) if m.sum() > 3 else (np.nan, np.nan)
        summary[key] = {"alpha_all": [round(a_all[0], 3), round(a_all[1], 3)], "alpha_tf>=75": [round(a_75[0], 3), round(a_75[1], 3)], "n_sizes": len(ns)}
    t = np.array(sizes) - 1.0; fl = np.array([res["flat"][str(n)] for n in sizes])
    summary["flatness"] = {"alpha_all": [round(x, 3) for x in c.fit_alpha(t, fl)], "alpha_tf>=75": [round(x, 3) for x in c.fit_alpha(t[t >= 75], fl[t >= 75])]}
    res["summary"] = summary
    json.dump(res, open(outf, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
