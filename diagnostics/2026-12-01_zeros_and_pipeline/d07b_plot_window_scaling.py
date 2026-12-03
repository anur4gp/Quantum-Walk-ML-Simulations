"""D07b: α of each classifier vs the window-scaling exponent β (y = x would mean α just reports the windows)."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as c

res = json.load(open(c.HERE / "d07_results.json"))
sizes = c.CFG["sizes"]; t = np.array(sizes) - 1.0
flat = json.load(open(c.HERE / "d04_results_rs0.json"))["flat"]
fl = np.array([flat[str(n)] for n in sizes]); a_flat = c.fit_alpha(t, fl)[0]
rows = {}
for key, d in res.items():
    beta, model, variant = key.split(":"); beta = float(beta[4:])
    ns = [n for n in sizes if str(n) in d and d[str(n)]["dc"]]
    if len(ns) < len(sizes): continue
    dc = np.array([d[str(n)]["dc"] for n in ns])
    a = c.fit_alpha(np.array(ns) - 1.0, dc)
    rows.setdefault(f"{model}:{variant}", []).append((beta, a[0], a[1], dc))
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax = axes[0]
for k, v in sorted(rows.items()):
    v.sort(); b = [r[0] for r in v]
    ax.errorbar(b, [r[1] for r in v], yerr=[r[2] for r in v], marker="o", capsize=3, label=k)
    print(k, [(r[0], round(r[1], 3), round(r[2], 3)) for r in v])
ax.plot([0, 0.7], [0, 0.7], "k:", label="α = β (pure window artefact)")
ax.axhline(a_flat, color="0.5", lw=2, alpha=0.5, label=f"flatness α={a_flat:.2f} (window-free)")
ax.set_xlabel("window scaling β   (windows ∝ (t_f/29)^-β)"); ax.set_ylabel("fitted α")
ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.set_title("Does α follow the windows or the walks?", fontsize=10)
ax = axes[1]
ax.loglog(t, fl, "k-", lw=2.2, alpha=0.5, label="flatness")
for i, (k, v) in enumerate(sorted(rows.items())):
    for beta, a, e, dc in v:
        if beta in (0.0, 0.5):
            ax.loglog(t, dc, ".-" if beta == 0 else "s--", ms=4, color=f"C{i}", lw=0.9, label=f"{k} β={beta:g}")
ax.set_xlabel("t_f"); ax.set_ylabel("Δθ_c"); ax.legend(fontsize=7); ax.grid(True, which="both", alpha=0.3)
fig.tight_layout(); fig.savefig(c.HERE / "d07_window_scaling.png", dpi=130)
