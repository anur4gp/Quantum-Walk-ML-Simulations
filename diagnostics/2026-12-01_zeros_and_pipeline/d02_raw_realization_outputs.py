"""D02: per-realization classifier output (before averaging) + the individual walks at Δθ_c.

Production config: deloc [0,0.03], loc [0.42,0.50], 1800 samples, seed 0, probe seed 1, 10 realizations.
"""
import sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as c

sizes = [int(a) for a in sys.argv[1:]] or [30, 100, 300, 1000]
out = {}
fig, axes = plt.subplots(2, len(sizes), figsize=(4.2 * len(sizes), 7), squeeze=False)
for j, n in enumerate(sizes):
    X, y, _ = c.dataset(n); tr, te = c.split(X, y)
    grid, P = c.probe(n)
    G, R, L = P.shape
    dflat, _ = c.flat_value(n, grid, P)
    out[n] = {"flat": dflat}
    for i, model in enumerate(["mlp", "svm"]):
        clf = c.make(model); clf.fit(X[tr], y[tr])
        p = clf.predict_proba(P.reshape(G * R, L))[:, 0].reshape(G, R)
        dc = c.read(model, grid, p.mean(1))
        # the band where realizations disagree (some > 0.5 and some < 0.5)
        mixed = grid[(p > 0.5).any(1) & (p < 0.5).any(1)]
        ax = axes[i, j]
        for r in range(R):
            ax.plot(grid, p[:, r], ".", ms=2.5, color="0.5", alpha=0.7)
        ax.plot(grid, p.mean(1), "k-", lw=1.2, label="mean of 10 (production)")
        ax.axvline(dc, color="C3", ls="--", label=f"Δθ_c={dc}")
        ax.axvline(dflat, color="C2", ls=":", label=f"flat={dflat}")
        if mixed.size:
            ax.axvspan(mixed.min(), mixed.max(), color="C1", alpha=0.12, label="realizations disagree")
        ax.set_xlim(0, 0.3 if n < 100 else 0.2)
        ax.set_title(f"{model.upper()} N={n} (t_f={n-1})", fontsize=10)
        ax.set_xlabel("Δθ"); ax.set_ylabel("P(deloc) per realization")
        ax.legend(fontsize=6.5, loc="upper right")
        sat = float(np.mean((p < 0.05) | (p > 0.95)))
        out[n][model] = {"dc_mean_rule": dc, "mixed_band": [float(mixed.min()), float(mixed.max())] if mixed.size else None,
                         "saturated_frac": sat}
        # "pick walks from set of 10": individual walks at Δθ_c, titled with their own P(deloc)
        k = int(np.flatnonzero(np.isclose(grid, dc))[0])
        f2, a2 = plt.subplots(2, 5, figsize=(17, 5.5), sharey=True)
        x = c.lattice_positions(n, "even")
        for r, a in enumerate(a2.ravel()):
            a.plot(x, P[k, r], lw=0.5, color="C3" if p[k, r] < 0.5 else "C0")
            a.set_title(f"walk {r}: P(deloc)={p[k, r]:.2f}", fontsize=9)
        f2.suptitle(f"{model.upper()} N={n}: the 10 individual probe walks at Δθ_c={dc} "
                    f"(blue = judged deloc, red = judged loc); flat estimate {dflat}", fontsize=10)
        f2.tight_layout(); f2.savefig(c.HERE / f"d02_walks_at_dc_{model}_N{n}.png", dpi=110); plt.close(f2)
fig.suptitle("Per-realization P(deloc) (grey dots) vs the 10-walk mean used in production (black)", fontsize=11)
fig.tight_layout(); fig.savefig(c.HERE / f"d02_per_realization_pdeloc_{'_'.join(map(str,sizes))}.png", dpi=120)
print(json.dumps(out, indent=1))
