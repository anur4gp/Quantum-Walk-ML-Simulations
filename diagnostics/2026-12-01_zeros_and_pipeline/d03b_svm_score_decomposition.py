"""D03b: split the SVM score w·x̂ into the smooth-weight part and the fine-scale-weight part.

w_smooth = moving average of w (window t_f/15), w_fine = w - w_smooth. For every probe walk
x̂ = P/P_max, score = w_smooth·x̂ + w_fine·x̂ + b. Report, inside the disagreement band,
how much of the within-Δθ score variance each part carries, and which part's sign agrees with the call.
"""
import sys, json
import numpy as np
from scipy.ndimage import uniform_filter1d
import common as c
from data.preprocess import normalize_pmax

res = {}
for n in [int(a) for a in sys.argv[1:]]:
    X, y, _ = c.dataset(n); tr, _ = c.split(X, y)
    grid, P = c.probe(n); G, R, L = P.shape
    clf = c.make("svm"); clf.fit(X[tr], y[tr])
    w, b = clf.weights, clf.intercept
    ws = uniform_filter1d(w, size=max(5, round((n - 1) / 15)), mode="constant"); wf = w - ws
    Xh = normalize_pmax(P.reshape(G * R, L))
    s_s, s_f = (Xh @ ws).reshape(G, R), (Xh @ wf).reshape(G, R)
    score = s_s + s_f + b
    band = (score > 0).any(1) & (score < 0).any(1)
    vs = np.mean([s_s[g].var() for g in np.flatnonzero(band)])
    vf = np.mean([s_f[g].var() for g in np.flatnonzero(band)])
    # Using ONLY the smooth part (with intercept refit so the training set still splits at 0)
    Xtr_h = normalize_pmax(X[tr])
    t_s = Xtr_h @ ws
    b_s = -0.5 * (t_s[y[tr] == 0].max() + t_s[y[tr] == 1].min()) if t_s[y[tr]==0].max() < t_s[y[tr]==1].min() else b
    frac_loc_smooth = ((s_s + b_s) > 0).mean(1)
    frac_loc_full = (score > 0).mean(1)
    # crossing where half the realizations are called localized
    cross = lambda f: float(grid[np.flatnonzero(f >= 0.5)[0]]) if (f >= 0.5).any() else None
    res[n] = {"band_points": int(band.sum()),
              "within_dtheta_var_smooth_part": float(vs), "within_dtheta_var_fine_part": float(vf),
              "fine_share_of_variance": round(float(vf / (vs + vf)), 3),
              "half_called_loc_full_w": cross(frac_loc_full),
              "half_called_loc_smooth_w_only": cross(frac_loc_smooth),
              "smooth_w_separates_training": bool(t_s[y[tr]==0].max() < t_s[y[tr]==1].min())}
    print(n, res[n], flush=True)
json.dump(res, open(c.HERE / "d03b_svm_score_decomposition.json", "w"), indent=1)
