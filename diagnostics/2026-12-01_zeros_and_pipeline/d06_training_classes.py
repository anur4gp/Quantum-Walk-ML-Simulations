"""D06: what the two training classes actually look like per N (mean, and 3 single walks, per class).

Also the class-separation margin of the edge/center ratio and how the localized class's width
compares with the lattice (does the 'localized' window give a dome at small N?).
"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
import common as c

sizes = [30, 50, 80, 100, 300, 1000]
TH0 = c.CFG["theta_0"]
fig, axes = plt.subplots(len(sizes), 2, figsize=(13, 2.3 * len(sizes)))
out = {}
for i, n in enumerate(sizes):
    X, y, cv = c.dataset(n); x = c.lattice_positions(n, "even"); tf = n - 1
    for j, lab in enumerate([0, 1]):
        ax = axes[i, j]; Xl = X[y == lab]
        for k in range(3):
            ax.plot(x / tf, Xl[k], lw=0.4, alpha=0.6)
        ax.plot(x / tf, Xl.mean(0), "k", lw=1.3)
        ax.set_title(f"N={n} t_f={tf}  label {lab} ({'deloc [0,0.03]' if lab == 0 else 'loc [0.42,0.50]'})  black=class mean", fontsize=8)
        ax.set_xlim(-1, 1)
    # rms width of the class-mean walk / t_f, and of the localized class relative to the ballistic peak
    m1 = X[y == 1].mean(0); w1 = np.sqrt((x ** 2 * m1).sum()) / tf
    m0 = X[y == 0].mean(0); w0 = np.sqrt((x ** 2 * m0).sum()) / tf
    out[n] = {"rms_width_over_tf_deloc": round(w0, 3), "rms_width_over_tf_loc": round(w1, 3),
              "rms_width_loc_over_sqrt_tf": round(np.sqrt((x ** 2 * m1).sum()) / np.sqrt(tf), 3)}
axes[-1, 0].set_xlabel("x / t_f"); axes[-1, 1].set_xlabel("x / t_f")
fig.tight_layout(); fig.savefig(c.HERE / "d06_training_classes.png", dpi=120)
print(json.dumps(out, indent=1))
