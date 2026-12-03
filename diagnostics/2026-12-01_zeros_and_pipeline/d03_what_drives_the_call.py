"""D03: at fixed Δθ inside the band where realizations disagree, what predicts the classifier's call?

Per realization:
  roughness  = std(P - smooth(P)) / mean(P) in the bulk |x| < 0.7 t cosθ0   (speckle / near-zero dips)
  dip_frac   = fraction of bulk sites with P < 0.2 * smooth(P)                  (the "zeros")
  edge_center= edge/center ratio of the *smoothed* walk                         (the shape / envelope)
  pmax_ratio = max(P) / mean bulk P                                             (what P_max normalisation divides by)
Rank-correlate each with P(deloc) *within* each Δθ (so the Δθ trend itself is removed), then pool.
Also: SVM weight vector vs x.
"""
import sys, json
import numpy as np
from scipy.stats import spearmanr, rankdata
from scipy.ndimage import uniform_filter1d
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as c

TH0 = c.CFG["theta_0"]

def features(P, n):
    x = c.lattice_positions(n, "even"); tf = n - 1; edge = tf * np.cos(TH0)
    w = max(5, int(round(tf / 15)))
    S = uniform_filter1d(P, size=w, axis=-1, mode="constant")
    bulk = np.abs(x) < 0.7 * edge
    Pb, Sb = P[..., bulk], S[..., bulk]
    rough = (Pb - Sb).std(-1) / Pb.mean(-1)
    dip = (Pb < 0.2 * Sb).mean(-1)
    u = np.abs(x) / edge
    ec = S[..., (u >= 0.5) & (u <= 1)].mean(-1) / S[..., u <= 0.25].mean(-1)
    pm = P.max(-1) / Pb.mean(-1)
    return {"roughness": rough, "dip_frac": dip, "edge_center(smoothed)": ec, "pmax_ratio": pm}

sizes = [int(a) for a in sys.argv[1:]] or [30, 100, 300]
res = {}
figw, axw = plt.subplots(len(sizes), 1, figsize=(10, 2.6 * len(sizes)), squeeze=False)
for j, n in enumerate(sizes):
    X, y, _ = c.dataset(n); tr, te = c.split(X, y)
    grid, P = c.probe(n); G, R, L = P.shape
    F = features(P, n)
    Ftr = features(X[tr], n)
    res[n] = {"train_class_means": {k: [float(v[y[tr] == 0].mean()), float(v[y[tr] == 1].mean())] for k, v in Ftr.items()}}
    for model in ["mlp", "svm"]:
        clf = c.make(model); clf.fit(X[tr], y[tr])
        p = clf.predict_proba(P.reshape(G * R, L))[:, 0].reshape(G, R)
        band = (p > 0.5).any(1) & (p < 0.5).any(1)
        out = {}
        for k, v in F.items():
            # within-Δθ ranks, pooled
            a = np.concatenate([rankdata(v[g]) for g in np.flatnonzero(band)])
            b = np.concatenate([rankdata(p[g]) for g in np.flatnonzero(band)])
            out[k] = round(float(spearmanr(a, b).correlation), 3)
        res[n][model] = {"n_band_points": int(band.sum()), "within_dtheta_spearman_vs_Pdeloc": out}
        if model == "svm":
            x = c.lattice_positions(n, "even")
            axw[j, 0].plot(x, clf.weights, lw=0.6)
            axw[j, 0].axhline(0, color="k", lw=0.5)
            axw[j, 0].set_title(f"SVM weights N={n} (positive → localized); input is P/P_max", fontsize=9)
figw.tight_layout(); figw.savefig(c.HERE / f"d03_svm_weights_{'_'.join(map(str,sizes))}.png", dpi=120)
print(json.dumps(res, indent=1))
json.dump(res, open(c.HERE / f"d03_results_{'_'.join(map(str,sizes))}.json", "w"), indent=1)
