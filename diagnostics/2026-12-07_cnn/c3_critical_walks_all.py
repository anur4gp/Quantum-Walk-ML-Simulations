"""C3: final P(x) at the transitional Δθ_c for the three fixed classifiers, side by side.

Exact SVM (raw), MLP L2=0.1 (40 bins, 3-seed average), CNN L2=0.1 (fixed widths, raw, 3-seed
average). Production windows; the 10 production probe walks at the grid point nearest each
Δθ_c (step 0.0025). Grey = individual walks, black = mean; flatness value in each title.
"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common3 as m
k, c = m.k, m.c
sol = m.HERE.parent / "2026-12-02_solutions"
svm = json.load(open(sol / "e1_results.json"))["prod:raw"]["dc_interp"]
mlp = json.load(open(sol / "e2_results.json"))["prod:bin40:alpha0.1"]["dc_ensemble"]
cnn = json.load(open(m.HERE / "c2_summary.json"))["fixed64:prod:l20.1"]["dc_seedavg"]
flat = json.load(open(m.HERE.parent / "2026-12-01_zeros_and_pipeline" / "d04_results_rs0.json"))["flat"]
show = [30, 100, 300, 500, 1000]
cols = [("Exact SVM", svm), ("MLP, L2=0.1 (40 bins)", mlp), ("CNN, L2=0.1", cnn)]
fig, axes = plt.subplots(len(show), 3, figsize=(16, 2.6 * len(show)))
for i, n in enumerate(show):
    grid, P = c.probe(n); x = c.lattice_positions(n, "even") / (n - 1)
    for j, (lab, dcs) in enumerate(cols):
        dc = dcs[k.SIZES.index(n)]; g = int(np.argmin(np.abs(grid - dc)))
        ax = axes[i, j]
        for row in P[g]: ax.plot(x, row, color="0.75", lw=0.4)
        ax.plot(x, P[g].mean(0), "k", lw=1.2); ax.set_xlim(-1, 1)
        ax.set_title(f"{lab}\nN={n} (t_f={n-1}): Δθ_c={dc:.4f}  (walks at {grid[g]:.4f}; flatness {flat[str(n)]:.4f})", fontsize=8.5)
        if j == 0: ax.set_ylabel("P(x)")
for ax in axes[-1]: ax.set_xlabel("x / t_f")
fig.suptitle("Final P(x) at the transitional Δθ_c — fixed SVM / MLP / CNN, production windows deloc [0,0.03] / loc [0.42,0.50], "
             "θ0=π/6, even lattice, t_f=N−1 — grey: 10 probe walks, black: mean", fontsize=10)
fig.tight_layout(); fig.savefig(m.HERE / "c3_critical_walks_svm_mlp_cnn.png", dpi=150)
for n in show:
    i = k.SIZES.index(n)
    print(f"N={n}: SVM {svm[i]:.4f}  MLP {mlp[i]:.4f}  CNN {cnn[i]:.4f}  flatness {flat[str(n)]}")
