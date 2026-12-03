"""E4: summary — α per method and window choice vs Paper A; Δθ_c vs t_f for the fixed pipeline."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common2 as k
c = k.c
e1 = json.load(open(k.HERE / "e1_results.json")); e2 = json.load(open(k.HERE / "e2_results.json"))
d04 = json.load(open(k.HERE.parent / "2026-12-01_zeros_and_pipeline" / "d04_results_rs0.json"))
d08 = json.load(open(k.HERE.parent / "2026-12-01_zeros_and_pipeline" / "d08_svm_convergence.json"))
W = ["prod", "narrowdeloc", "lowloc", "scaled0.3", "scaled0.5"]
WL = ["production\n[0,.03] / [.42,.50]", "narrow deloc\n[0,.01] / [.42,.50]", "lower loc\n[0,.03] / [.30,.40]", "scaled β=0.3", "scaled β=0.5"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.5))
a1.axhspan(0.32, 0.40, color="C0", alpha=0.10, label="Paper A SVM 0.36±0.04")
a1.axhspan(0.30, 0.34, color="C1", alpha=0.12, label="Paper A MLP 0.32±0.02")
a1.axhline(0.46, color="0.5", ls=":", label="Paper A IPR 0.46")
x = np.arange(len(W))
series = {
    "exact SVM, raw": ([e1[f"{w}:raw"]["alpha_dc_interp"][:2] for w in W], "C0", "o"),
    "exact SVM, 40 bins": ([e1[f"{w}:bin40"]["alpha_dc_interp"][:2] for w in W], "C9", "s"),
    "MLP L2=0.1, 40 bins (3-seed ens.)": ([e2[f"{w}:bin40:alpha0.1"]["alpha_ensemble"] for w in W], "C1", "D"),
}
for i, (lab, (v, col, mk)) in enumerate(series.items()):
    a1.errorbar(x + (i - 1) * 0.1, [a for a, e in v], yerr=[e for a, e in v], fmt=mk, color=col, capsize=3, label=lab)
sgd = d08["default_tol1e-3:raw"]["alpha_per_seed"]
a1.plot([-0.3] * len(sgd), sgd, "x", color="C3", label="production SVM, 5 seeds (prod. windows)")
a1.plot([-0.2], [d04["summary"]["mlp:raw"]["alpha_all"][0]], "x", color="C5", ms=9, mew=2, label="production MLP (prod. windows)")
a1.axvline(2.5, color="k", lw=0.6); a1.text(2.55, 0.12, "windows scaled with t\n(not Paper A's protocol)", fontsize=8)
a1.set_xticks(x); a1.set_xticklabels(WL, fontsize=8); a1.set_ylabel("fitted α (all 16 sizes, t_f = 29–999)")
a1.set_ylim(0.05, 0.55); a1.grid(alpha=0.3); a1.legend(fontsize=7, loc="upper left"); a1.set_title("α by method and training windows", fontsize=10)
t = k.TF; flat = np.array([d04["flat"][str(n)] for n in k.SIZES])
a2.loglog(t, flat, "k-", lw=2.2, alpha=0.45, label="flatness (no classifier), α=0.50")
a2.loglog(t, [d04["svm:raw"][str(n)]["dc"] for n in k.SIZES], "x--", color="C3", label="production SVM (seed 0), α=0.28")
a2.loglog(t, [d04["mlp:raw"][str(n)]["dc"] for n in k.SIZES], "x--", color="C5", label="production MLP, α=0.21")
a2.loglog(t, e1["prod:raw"]["dc_interp"], "o-", color="C0", label=f"exact SVM raw, α={e1['prod:raw']['alpha_dc_interp'][0]:.2f}")
a2.loglog(t, e2["prod:bin40:alpha0.1"]["dc_ensemble"], "D-", color="C1", ms=4, label=f"MLP L2=0.1 40 bins, α={e2['prod:bin40:alpha0.1']['alpha_ensemble'][0]:.2f}")
a2.set_xlabel("t_f"); a2.set_ylabel("Δθ_c"); a2.grid(True, which="both", alpha=0.3); a2.legend(fontsize=8)
a2.set_title("Production windows: before vs after the fixes", fontsize=10)
fig.tight_layout(); fig.savefig(k.HERE / "e4_summary.png", dpi=130)
