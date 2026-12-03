"""D05: plot D04 -- Δθ_c vs t_f (log-log) per representation, against flatness; α table."""
import sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as c

rs = int(sys.argv[1]) if len(sys.argv) > 1 else 0
res = json.load(open(c.HERE / f"d04_results_rs{rs}.json"))
sizes = c.CFG["sizes"]; t = np.array(sizes) - 1.0
flat = np.array([res["flat"][str(n)] for n in sizes], float)
variants = ["raw", "sublattice", "smooth", "bin20", "bin40", "lograw", "logbin40", "avg10"]
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for ax, model in zip(axes, ["svm", "mlp"]):
    ax.loglog(t, flat, "k-", lw=2.2, alpha=0.5, label=f"flatness  α={res['summary']['flatness']['alpha_all'][0]:.2f}")
    for i, v in enumerate(variants):
        key = f"{model}:{v}"
        if key not in res: continue
        dc = np.array([res[key][str(n)]["dc"] if res[key].get(str(n)) and res[key][str(n)]["dc"] else np.nan for n in sizes])
        a = res["summary"][key]["alpha_all"]; a75 = res["summary"][key]["alpha_tf>=75"]
        ax.loglog(t, dc, "o-" if v == "raw" else ".-", lw=1.6 if v == "raw" else 0.9, ms=5,
                  color="C3" if v == "raw" else f"C{i}", label=f"{v:10s} α={a[0]:.2f}±{a[1]:.2f} (t≥75: {a75[0]:.2f})")
    ref = {"svm": 0.36, "mlp": 0.32}[model]
    ax.loglog(t, 0.12 * (t / 99) ** -ref, "k--", lw=0.8, label=f"Paper A slope {ref} (through flat @ t=99)")
    ax.set_title(f"{model.upper()}: Δθ_c vs t_f by input representation (rs={rs})", fontsize=10)
    ax.set_xlabel("t_f"); ax.set_ylabel("Δθ_c"); ax.legend(fontsize=7); ax.grid(True, which="both", alpha=0.3)
fig.tight_layout(); fig.savefig(c.HERE / f"d05_representation_sweep_loglog_rs{rs}.png", dpi=130)

print(f"{'variant':22s} {'α all':>14s} {'α t≥75':>14s}  " + " ".join(f"{n:>6d}" for n in sizes))
print(f"{'flatness':22s} {str(res['summary']['flatness']['alpha_all']):>14s} {str(res['summary']['flatness']['alpha_tf>=75']):>14s}  " + " ".join(f"{x:6.4f}" for x in flat))
for model in ["svm", "mlp"]:
    for v in variants:
        key = f"{model}:{v}"
        if key not in res: continue
        s = res["summary"][key]
        row = " ".join(f"{res[key][str(n)]['dc']:6.4f}" if res[key].get(str(n)) and res[key][str(n)]['dc'] else "  None" for n in sizes)
        accmin = min(res[key][str(n)]["acc"] for n in sizes if str(n) in res[key])
        print(f"{key:22s} {str(s['alpha_all']):>14s} {str(s['alpha_tf>=75']):>14s}  {row}  minacc={accmin:.3f}")
