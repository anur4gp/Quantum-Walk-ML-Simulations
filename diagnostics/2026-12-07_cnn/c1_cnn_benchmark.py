"""C1: CNN benchmark, same protocol as the SVM/MLP diagnostics.

Production data (windows by name, 1800 samples, seed 0, 80/20), production probe walks,
16 sizes. Paper A rule (first P(deloc) < 0.5) on the grid, plus the interpolated crossing.
usage: c1_cnn_benchmark.py WIDTHS WINDOW L2 SEEDS [MAX_N] [VARIANT raw|bin40|...] [EPOCHS]
  WIDTHS: paperA (top-down, 2N sites -> halves; Paper A Sec. III B 3) | fixed64 (bottom-up geometric to 64; ours)
"""
import sys, json, time
import numpy as np
import common3 as m
from models.cnn import CNNClassifier, bottom_up_filters
k, c = m.k, m.c
widths, wname, l2 = sys.argv[1], sys.argv[2], float(sys.argv[3])
seeds = [int(s) for s in sys.argv[4].split(",")]
max_n = int(sys.argv[5]) if len(sys.argv) > 5 else 10**9
variant = sys.argv[6] if len(sys.argv) > 6 else "raw"   # input representation (k.T)
f_in, _norm = k.T[variant]
epochs = int(sys.argv[7]) if len(sys.argv) > 7 else 10   # Paper A: 10
filt = None if widths == "paperA" else bottom_up_filters(4, top=int(widths[5:]))
outf = m.HERE / f"c1_results_{widths}_{variant}_ep{epochs}_l2{l2:g}.json"
key = f"{widths}:{wname}:l2{l2:g}" + ("" if variant == "raw" else f":{variant}") + ("" if epochs == 10 else f":ep{epochs}")
for n in [n for n in k.SIZES if n <= max_n]:
    X, y, tr, te = k.data(wname, n); grid, P = c.probe(n); G, R, L = P.shape
    for rs in seeds:
        res = json.load(open(outf)) if outf.exists() else {}
        if f"{n}:{rs}" in res.get(key, {}): continue
        t = time.time()
        Xin, Pin, Xte_ = f_in(X[tr], n), f_in(P.reshape(G * R, L), n), f_in(X[te], n)
        cnn = CNNClassifier(filters=filt, l2=l2, epochs=epochs, random_state=rs).fit(Xin, y[tr]); tfit = time.time() - t
        p = cnn.predict_proba(Pin)[:, 0].reshape(G, R)
        rec = {"dc": c.first_below_half(grid, p.mean(1)), "dc_interp": k.crossing(grid, p.mean(1)),
               "p": np.round(p.mean(1), 4).tolist(), "acc": cnn.score(Xte_, y[te]),
               "sat": float(np.mean((p < .02) | (p > .98))), "fit_s": round(tfit, 1), "params": cnn.n_params,
               "filters": list(cnn.filters_)}
        res = json.load(open(outf)) if outf.exists() else {}
        res.setdefault(key, {})[f"{n}:{rs}"] = rec
        json.dump(res, open(outf, "w"))
        print(f"{key} N={n} rs={rs} dc={rec['dc']} interp={rec['dc_interp']} acc={rec['acc']:.3f} sat={rec['sat']:.2f} "
              f"fit={tfit:.0f}s params={rec['params']}", flush=True)
