"""C2: α per CNN config (per seed, and the seed-averaged P(deloc) curve), seed spread, saturation."""
import json
import numpy as np
import common3 as m
k, c = m.k, m.c
res = {}
for fpath in sorted(m.HERE.glob("c1_results*.json")):
    res.update(json.load(open(fpath)))
grid = c.probe(30)[0]
out = {}
for key, d in res.items():
    seeds = sorted({int(s.split(":")[1]) for s in d})
    ns = [n for n in k.SIZES if all(f"{n}:{s}" in d for s in seeds)]
    if len(ns) < 4: continue
    t = np.array(ns) - 1.0
    dc = np.array([[d[f"{n}:{s}"]["dc_interp"] or np.nan for n in ns] for s in seeds])
    ens = [k.crossing(grid, np.mean([d[f"{n}:{s}"]["p"] for s in seeds], 0)) for n in ns]
    o = {"sizes": f"{ns[0]}-{ns[-1]} ({len(ns)})", "seeds": seeds,
         "alpha_per_seed": [round(c.fit_alpha(t, x)[0], 3) for x in dc],
         "alpha_seedavg": [round(v, 3) for v in c.fit_alpha(t, ens)],
         "rel_seed_spread": round(float(np.nanmedian(dc.std(0) / dc.mean(0))), 3) if len(seeds) > 1 else None,
         "saturated": round(float(np.mean([d[f"{n}:{s}"]["sat"] for n in ns for s in seeds])), 2),
         "min_acc": min(d[f"{n}:{s}"]["acc"] for n in ns for s in seeds),
         "dc_seedavg": [round(x, 4) if x else None for x in ens]}
    out[key] = o
    print(key, {kk: v for kk, v in o.items() if kk != "dc_seedavg"})
json.dump(out, open(m.HERE / "c2_summary.json", "w"), indent=1)
