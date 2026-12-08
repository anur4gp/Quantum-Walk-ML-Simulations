"""E5: final P(x) at the transitional Δθ_c of the fixed pipelines, for several N.

Exact SVM (raw input) and MLP L2=0.1 (40 bins, 3-seed average), production windows.
The walks shown are the 10 production probe walks at the grid point nearest each Δθ_c
(grid step 0.0025); grey = individual walks, black = their mean. The classifier-free
flatness value is in each title for reference. Third column: production MLP, for comparison.
"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common2 as k
c = k.c
e1 = json.load(open(k.HERE / "e1_results.json"))["prod:raw"]["dc_interp"]
e2 = json.load(open(k.HERE / "e2_results.json"))["prod:bin40:alpha0.1"]["dc_ensemble"]
d04 = json.load(open(k.HERE.parent / "2026-12-01_zeros_and_pipeline" / "d04_results_rs0.json"))
show = [30, 100, 300, 500, 1000]
cols = [("Exact SVM (fixed)", e1), ("MLP L2=0.1, 40 bins (fixed)", e2),
        ("Production MLP (before)", [d04["mlp:raw"][str(n)]["dc"] for n in k.SIZES])]
fig, axes = plt.subplots(len(show), 3, figsize=(16, 2.6 * len(show)))
for i, n in enumerate(show):
    grid, P = c.probe(n); x = c.lattice_positions(n, "even") / (n - 1)
    flat = d04["flat"][str(n)]
    for j, (lab, dcs) in enumerate(cols):
        dc = dcs[k.SIZES.index(n)]; g = int(np.argmin(np.abs(grid - dc)))
        ax = axes[i, j]
        for row in P[g]: ax.plot(x, row, color="0.75", lw=0.4)
        ax.plot(x, P[g].mean(0), "k", lw=1.2)
        ax.set_xlim(-1, 1)
        ax.set_title(f"{lab}\nN={n} (t_f={n-1}): Δθ_c={dc:.4f}  (walks at {grid[g]:.4f}; flatness {flat:.4f})", fontsize=8.5)
        if j == 0: ax.set_ylabel("P(x)")
for ax in axes[-1]: ax.set_xlabel("x / t_f")
fig.suptitle("Final P(x) at the transitional Δθ_c, production windows deloc [0,0.03] / loc [0.42,0.50], θ0=π/6, "
             "even lattice, t_f=N−1 — grey: 10 probe walks, black: mean", fontsize=10)
fig.tight_layout(); fig.savefig(k.HERE / "e5_critical_walks_fixed.png", dpi=150)
for n in show:
    i = k.SIZES.index(n)
    print(f"N={n}: SVM {e1[i]:.4f}  MLP(fixed) {e2[i]:.4f}  MLP(prod) {cols[2][1][i]}  flatness {d04['flat'][str(n)]}")
