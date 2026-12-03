"""D07: is α a property of the walks or of the training windows?

Windows scaled with t_f:  s(t) = (t_f / 29)^(-β),
   deloc = [0, 0.03 s],  loc = [0.42 s, 0.50 s]     (β = 0 is production; identical at t_f = 29)
Same probe walks (production seeds) for every β. If the classifier's α tracks β, the exponent
is set by the window choice rather than by the walks.

usage: d07_window_scaling.py BETA[,BETA...] [variant=raw|bin40] [models=svm,mlp]
"""
import sys, json, time
import numpy as np
import common as c
from d04_representation_sweep import T

betas = [float(b) for b in sys.argv[1].split(",")]
variant = sys.argv[2] if len(sys.argv) > 2 else "raw"
models = sys.argv[3].split(",") if len(sys.argv) > 3 else ["svm", "mlp"]
sizes = c.CFG["sizes"]
outf = c.HERE / "d07_results.json"
for beta in betas:
    for n in sizes:
        tf = n - 1; s = (tf / 29) ** (-beta)
        deloc = (0.0, round(0.03 * s, 6)); loc = (round(0.42 * s, 6), round(0.50 * s, 6))
        X, y, _ = c.dataset(n, deloc=deloc, loc=loc); tr, te = c.split(X, y)
        grid, P = c.probe(n); G, R, L = P.shape
        f, norm = T[variant]
        for model in models:
            res = json.load(open(outf)) if outf.exists() else {}
            key = f"beta{beta:g}:{model}:{variant}"
            if str(n) in res.get(key, {}): continue
            clf = c.make(model, normalize=norm); clf.fit(f(X[tr], n), y[tr])
            p = clf.predict_proba(f(P.reshape(G * R, L), n))[:, 0].reshape(G, R).mean(1)
            dc = c.read(model, grid, p)
            res.setdefault(key, {})[str(n)] = {"dc": dc, "deloc": deloc, "loc": loc, "acc": clf.score(f(X[te], n), y[te])}
            json.dump(res, open(outf, "w"), indent=1)
            print(f"β={beta} N={n} {model}:{variant} windows {deloc} {loc} dc={dc}", flush=True)
