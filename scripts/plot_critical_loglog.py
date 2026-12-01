#!/usr/bin/env python3
"""Log-log of Delta_theta_c vs t_f, power-law fit, and a comparison table with Paper A.

Reads notes/critical_vs_time_results[_svm][_samples<S>][_deloc<high>].json (from
scripts/plot_critical_vs_time.py). The log-log figure is for ``--model`` (``flat`` =
the classifier-free flatness estimate stored in the MLP results); the table lists
every model, sample count and delocalized window that has results, plus the
flatness estimate, and a per-size panel comparing Delta_theta_c across them.
Fit: log Delta_theta_c = log A - alpha log t_f, ordinary least squares; the
uncertainty is the standard error of the slope, which like Paper A's Table I
reflects only the scatter about the line.

    python3 scripts/plot_critical_loglog.py [--model mlp|svm|flat] [--samples 1800] [--deloc 0.03] [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RESULTS = {
    "mlp": ROOT / "notes" / "critical_vs_time_results.json",
    "svm": ROOT / "notes" / "critical_vs_time_results_svm.json",
}
BASE_SAMPLES = 1800  # sample count of the files above; others carry a _samples<S> suffix
SAMPLE_COUNTS = (1800, 3000)
DELOC_HIGHS = (0.01, 0.03)  # upper ends of the delocalized windows run so far; 0.01 = baseline
FLAT_KEY = "delta_theta_flat"


def results_path(model: str, samples: int, deloc: float = DELOC_HIGHS[0]) -> Path:
    path = RESULTS[model]
    suffix = ("" if samples == BASE_SAMPLES else f"_samples{samples}") + \
        ("" if deloc == DELOC_HIGHS[0] else f"_deloc{deloc:g}")
    return path.with_name(f"{path.stem}{suffix}.json")

# Paper A, Table I, discrete random rotation column: Delta_theta_c ~ N^-alpha.
PAPER_A_ALPHA: list[tuple[str, float, float]] = [
    ("SVM", 0.36, 0.04),
    ("MLP NN", 0.32, 0.02),
    ("CNN", 0.39, 0.07),
    ("MoI", 0.62, 0.02),
    ("Human", 0.32, 0.01),
    ("IPR", 0.46, 0.02),
]


def fit_power_law(t: np.ndarray, dc: np.ndarray) -> tuple[float, float, float]:
    """Return (alpha, alpha_err, A) for dc = A * t^-alpha."""
    coef, cov = np.polyfit(np.log(t), np.log(dc), 1, cov=True)
    return float(-coef[0]), float(np.sqrt(cov[0, 0])), float(np.exp(coef[1]))


def load(model: str, samples: int = BASE_SAMPLES, deloc: float = DELOC_HIGHS[0],
         key: str = "delta_theta_c") -> tuple[dict, np.ndarray, np.ndarray]:
    """(config, t_f, rec[key]) for one results file, dropping sizes with no crossing."""
    data = json.loads(results_path(model, samples, deloc).read_text())
    recs = [r for r in data["records"] if r.get(key) is not None]
    t = np.array([r["t_f"] for r in recs], dtype=float)
    dc = np.array([r[key] for r in recs], dtype=float)
    return data["config"], t, dc


def plot_loglog(t, dc, alpha, err, amp, cfg, overwrite, model: str) -> Path:
    import matplotlib.pyplot as plt

    from plotting.style import CHANNEL_STYLE, save_figure

    style = CHANNEL_STYLE[cfg["channel"]]
    fig, ax = plt.subplots(figsize=(7, 5))
    name = "Flatness (edge/center = 1)" if model == "flat" else model.upper()
    ax.loglog(t, dc, linestyle="none", marker="o", color=style["color"],
              label=f"{name}, {style['label']} ($\\Delta\\theta$)")
    tt = np.geomspace(t.min(), t.max(), 100)
    ax.loglog(tt, amp * tt**-alpha, color="black", linestyle="dashed",
              label=f"fit: $\\Delta\\theta_c \\propto t_f^{{-\\alpha}}$, "
                    f"$\\alpha = {alpha:.2f} \\pm {err:.2f}$")
    ax.set_xlabel(r"final time $t_f$ (steps)")
    ax.set_ylabel(r"$\Delta\theta_c$")
    ax.set_title(r"Critical $\Delta\theta_c$ vs final time $t_f$, log-log"
                 f"\n$\\theta_0=\\pi/6$, lattice $x=-N..N$ (no 0), $t_f=N-1$, "
                 f"{cfg['n_samples']} training samples, seed {cfg['seed']}, "
                 f"deloc window {cfg['window_delocalized']}",
                 fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    suffix = ("" if cfg["n_samples"] == BASE_SAMPLES else f"_samples{cfg['n_samples']}") + \
        ("" if cfg["window_delocalized"][1] == DELOC_HIGHS[0] else f"_deloc{cfg['window_delocalized'][1]:g}")
    path = save_figure(fig, f"{model}_critical_vs_time_loglog{suffix}", overwrite=overwrite)
    plt.close(fig)
    return path


def plot_table(ours: dict[str, tuple], per_size: dict[str, dict[int, float]],
               overwrite: bool) -> Path:
    """``ours`` maps row label -> (alpha, err, t, dc), one highlighted row each;
    ``per_size`` maps column label -> {t_f: Delta_theta_c} for the per-size panel."""
    import matplotlib.pyplot as plt

    from plotting.style import save_figure

    rows, point_rows = [], []
    for label, (alpha, err, t, dc) in ours.items():
        d = 3 if err < 0.01 else 2  # keep a sub-0.01 error from printing as 0.00
        rows.append([f"This work: {label}", f"{alpha:.{d}f} ± {err:.{d}f}"])
        i490 = int(np.argmin(np.abs(t - 490)))
        point_rows.append([f"This work: {label}, t_f = {int(t[i490])}", f"{dc[i490]:.3f}"])
    n_ours = len(rows)
    rows += [[f"Paper A: {name}", f"{a:.2f} ± {e:.2f}"] for name, a, e in PAPER_A_ALPHA]
    point_rows += [
        ["Paper A, Fig. 1(b): critical example, N = 490", "0.035"],
        ["Paper A, Fig. 1(c): already localized, N = 490", "0.09"],
    ]
    cols = list(per_size)
    t_all = sorted({t for col in per_size.values() for t in col})
    size_rows = [[f"{int(t)}"] + [("—" if t not in per_size[c] else f"{per_size[c][t]:.4f}")
                                  for c in cols] for t in t_all]

    heights = [len(rows) + 1, len(point_rows) + 1, len(size_rows) + 2]
    fig, axes = plt.subplots(3, 1, figsize=(10, 0.3 * sum(heights) + 1.5),
                             gridspec_kw={"height_ratios": heights})
    for ax, data, header, title, widths in (
        (axes[0], rows, ["Method", "Exponent α"],
         r"Scaling exponent α in $\Delta\theta_c \propto N^{-\alpha}$ — discrete random rotation, $\theta_0=\pi/6$",
         [0.78, 0.22]),
        (axes[1], point_rows, ["Source", "Δθ"],
         "Single critical values near N ≈ 500 (Paper A gives no table of Δθ_c, only these examples)",
         [0.78, 0.22]),
        (axes[2], size_rows, ["t_f"] + cols,
         "Δθ_c per final time, seed 0, 1800 samples (deloc window in brackets)",
         [0.08] + [0.92 / len(cols)] * len(cols)),
    ):
        ax.axis("off")
        tbl = ax.table(cellText=data, colLabels=header, loc="center",
                       cellLoc="left" if ax is not axes[2] else "center", colWidths=widths)
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8 if ax is axes[2] else 9)
        tbl.scale(1, 1.3)
        for (r, _), cell in tbl.get_celld().items():
            if r == 0:
                cell.set_text_props(weight="bold")
                cell.set_facecolor("0.88")
                if ax is axes[2]:
                    cell.set_height(cell.get_height() * 1.8)
            elif ax is not axes[2] and r <= n_ours:
                cell.set_facecolor("#fde7e7")
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    path = save_figure(fig, "mlp_critical_comparison_table", overwrite=overwrite)
    plt.close(fig)
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=tuple(RESULTS) + ("flat",), default="mlp")
    p.add_argument("--samples", type=int, default=BASE_SAMPLES,
                   help="training-sample count whose log-log figure to draw")
    p.add_argument("--deloc", type=float, default=DELOC_HIGHS[-1],
                   help="upper end of the delocalized window whose log-log figure to draw")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    ours: dict[str, tuple] = {}
    per_size: dict[str, dict[int, float]] = {}
    want = (args.model, args.samples, args.deloc)
    for deloc in DELOC_HIGHS:
        for samples in SAMPLE_COUNTS:
            for model in RESULTS:
                if not results_path(model, samples, deloc).exists():
                    continue
                cfg, t, dc = load(model, samples, deloc)
                cfg.setdefault("model", model)  # MLP results predate the key
                alpha, err, amp = fit_power_law(t, dc)
                label = f"{model.upper()}, {samples} samples, deloc [0, {deloc:g}]"
                print(f"{label}: alpha = {alpha:.3f} +- {err:.3f}   A = {amp:.3f}   "
                      f"({t.size} points, seed {cfg['seed']})")
                ours[label] = (alpha, err, t, dc)
                if samples == BASE_SAMPLES:
                    per_size[f"{model.upper()}\n[0, {deloc:g}]"] = dict(zip(t, dc))
                if (model, samples, deloc) == want:
                    print(f"saved {plot_loglog(t, dc, alpha, err, amp, cfg, args.overwrite, model)}")
    # Classifier-free flatness estimate: the probe walks do not depend on the
    # training window, so read it from the newest MLP run that recorded it.
    for deloc in DELOC_HIGHS[::-1]:
        path = results_path("mlp", BASE_SAMPLES, deloc)
        if path.exists() and FLAT_KEY in json.loads(path.read_text())["records"][0]:
            cfg, t, dc = load("mlp", BASE_SAMPLES, deloc, FLAT_KEY)
            alpha, err, amp = fit_power_law(t, dc)
            label = "Claude estimate: flatness, edge/center = 1 (no classifier)"
            print(f"{label}: alpha = {alpha:.3f} +- {err:.3f}   A = {amp:.3f}   ({t.size} points)")
            ours[label] = (alpha, err, t, dc)
            per_size = {"Claude\nflatness": dict(zip(t, dc)), **per_size}
            if args.model == "flat":
                print(f"saved {plot_loglog(t, dc, alpha, err, amp, cfg, args.overwrite, 'flat')}")
            break
    print(f"saved {plot_table(ours, per_size, args.overwrite)}")


if __name__ == "__main__":
    main()
