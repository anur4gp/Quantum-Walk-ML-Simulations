# Solutions tested 2026-12-02

Follows `../2026-12-01_zeros_and_pipeline/`. Same production data, probe walks,
16 sizes (t_f = 29–999) and fit (all sizes) unless stated. Nothing in `src/`
or the production scripts was changed; these are tested proposals.
Summary figure: `e4_summary.png`.

## Fixes and their effect (production windows: deloc [0, 0.03], loc [0.42, 0.50])

| Pipeline | α | seed dependence |
|---|---|---|
| Production SVM (SGD, stops at epoch 7) | 0.11–0.37 depending on seed (0.28 at seed 0) | huge |
| **Exact SVM** (same objective, solved to the true minimum) | **0.354 ± 0.010** raw, 0.330 ± 0.016 binned | none (deterministic) |
| Production MLP (L2 = 1e-3) | 0.21 ± 0.03 (0.18–0.22 over seeds) | 10 % on Δθ_c |
| **MLP, L2 = 0.1, 40 bins, 3-seed average** | **0.352 ± 0.009** (raw input: 0.369 ± 0.010) | 0.4 % on Δθ_c |
| Paper A, Table I | SVM 0.36 ± 0.04, MLP 0.32 ± 0.02 | not reported |

1. **SVM: solve the objective exactly (e1).** `ExactMHSVM` in `common2.py`
   minimises sklearn's modified-Huber + L2 (alpha 1e-4) with L-BFGS. It reaches
   an objective 10–75× lower than 3000-epoch SGD and 200–3000× lower than
   production SGD. Its weights are small (|w| ≈ 0.4–0.9 vs 3–22), so outputs
   are graded rather than all 0/1 (55–65 % saturated vs 93–99.9 %).
2. **MLP: stronger L2 (e2).** Raising sklearn's alpha from 1e-3 to 0.1 makes
   the MLP seed-independent and puts it on top of the exact SVM. At 1e-2 it
   is still seed-noisy; 1.0 gives the same as 0.1 (0.365).
3. **Read-off and probe size barely matter.** Interpolating the 0.5 crossing
   instead of snapping to the grid, and 30 probe walks instead of 10, change
   α by ≤ 0.01. The interpolated crossing does remove the `max_confusion`
   tie hazard, so it is still worth using.
4. **Binning (40 bins).** With the fixes in place it no longer matters much
   (0.33 vs 0.35 for the SVM). Its earlier gain for the MLP was mostly
   reduced seed noise.

## Window sensitivity of the fixed pipelines (e1, e2)

| Windows (deloc / loc) | exact SVM raw | exact SVM 40 bins | MLP L2=0.1 40 bins |
|---|---|---|---|
| [0, 0.03] / [0.42, 0.50] (production) | 0.354 | 0.330 | 0.352 |
| [0, 0.01] / [0.42, 0.50] | 0.378 | 0.350 | 0.381 |
| [0, 0.03] / [0.30, 0.40] | 0.312 | 0.308 | 0.334 |
| scaled with t_f, β = 0.3 | 0.423 | 0.413 | 0.436 |
| scaled with t_f, β = 0.5 | 0.475 | 0.477 | 0.487 |

- With **fixed** windows (what Paper A appears to do), α = 0.31–0.38 across
  sensible choices, inside Paper A's SVM band and around its MLP value.
- Windows that **shrink with t** raise α toward IPR/flatness (0.42–0.49).
  This is a protocol choice, not a fix.
- **Correction to 2026-12-01 (d07):** the "window-independent α ≈ 0.44" of the
  3000-epoch SGD SVM was an artefact of SGD not converging. Solved exactly,
  the SVM depends on the windows like the MLP does, but both now agree with
  each other for any given window choice.
- Fitting only t_f ≥ 75 (Paper A's range) adds 0.03–0.05 to every α above.

## Paper A Fig. 4(b) check (e3)

N = 100, odd lattice (Paper A's), exact SVM. For every deloc upper end ≤ 0.06
paired with any of four loc windows, Δθ_c = 0.128–0.139 and P(deloc) ≈ 1 up to
0.09–0.095, so the plateau of Fig. 4(b) is reproduced and the result is
window-robust. Fig. 4(b)'s crossing at **0.205** is reached only with a deloc
window reaching **0.15**, which at N = 100 is past the transition (flatness 0.12).
This is an inference about Paper A's windows, not something they state.

## Files

| File | What |
|---|---|
| `common2.py` | extra probe walks, exact SVM, interpolated crossing, named window sets |
| `e1_exact_svm.py`, `e1_results.json`, `e1.log` | exact SVM × 5 window sets × raw/bin40 × 3 read-offs |
| `e2_mlp_regularization.py`, `e2_results.json`, `e2_*.log` | MLP L2 strength, seeds 0–2, ensemble |
| `e3_paperA_fig4b_windows.py`, `.json` | which windows reproduce Paper A Fig. 4(b) |
| `e4_summary_figure.py`, `e4_summary.png` | summary |
