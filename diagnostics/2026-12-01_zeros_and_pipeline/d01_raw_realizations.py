"""D01: raw single realizations, linear + log, N and N+1, both lattices. Where are the zeros?"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from qw.walk import run_walk, lattice_positions
from qw.observables import probability

OUT = Path(__file__).parent
TH0 = np.pi / 6

def P(n, dth, seed, parity):
    r = run_walk(n, "discrete_coin", TH0, dth, seed=seed, parity=parity)
    return lattice_positions(n, parity), probability(r.psi_plus, r.psi_minus)

fig, axes = plt.subplots(4, 3, figsize=(16, 14))
for row, (n, parity) in enumerate([(100, "even"), (101, "even"), (100, "odd"), (101, "odd")]):
    for col, dth in enumerate([0.01, 0.10, 0.45]):
        ax = axes[row, col]
        x, p = P(n, dth, 7, parity)
        zero = p < 1e-14
        ax.plot(x, p, "-", lw=0.6, color="gray")
        ax.plot(x[::2], p[::2], ".", ms=3, color="C0", label="array idx even")
        ax.plot(x[1::2], p[1::2], ".", ms=3, color="C3", label="array idx odd")
        ax.set_title(f"{parity} lattice, n={n}, Δθ={dth}  exact-zero sites={int((p==0).sum())}/{p.size}", fontsize=9)
        ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT / "d01_raw_realizations_linear.png", dpi=140)

# zoom near the center to see pairing / zero pattern
fig, axes = plt.subplots(2, 2, figsize=(14, 7))
for ax, (n, parity) in zip(axes.ravel(), [(100, "even"), (101, "even"), (100, "odd"), (101, "odd")]):
    x, p = P(n, 0.01, 7, parity)
    m = np.abs(x) <= 12
    ax.stem(x[m], p[m])
    ax.set_title(f"{parity} lattice n={n} (t_f={n-1 if parity=='even' else n}), Δθ=0.01, centre zoom", fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "d01_centre_zoom.png", dpi=140)

# log scale
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, dth in zip(axes, [0.01, 0.10, 0.45]):
    x, p = P(500, dth, 7, "even")
    ax.semilogy(x, np.maximum(p, 1e-40), lw=0.5)
    ax.set_ylim(1e-40, 1)
    ax.set_title(f"even lattice N=500, Δθ={dth}, log scale")
plt.tight_layout(); plt.savefig(OUT / "d01_log_N500.png", dpi=140)

# numeric pairing check
for n in (100, 101):
    x, p = P(n, 0.01, 7, "even")
    i0 = n  # index of x=+1
    print(f"even n={n} t_f={n-1}: P(+1..+8) =", np.round(p[i0:i0+8] * 1e3, 4))
for n in (100, 101):
    x, p = P(n, 0.01, 7, "odd")
    print(f"odd n={n} t_f={n}: P(0..7) =", np.round(p[n:n+8] * 1e3, 4))
