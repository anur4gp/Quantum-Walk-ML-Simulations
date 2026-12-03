# Diagnostics 2026-12-01 — zeros, raw realizations, and the rest of the pipeline

Follows the meeting notes at the top of `scripts/plot_critical_vs_time.py`.
Nothing in `src/` or the production scripts was changed by these
diagnostics. Every run below uses the production setup unless stated:
discrete coin, Paper B even lattice, t_f = N − 1, deloc window [0, 0.03],
loc window [0.42, 0.50], 1800 samples (80/20), sim seed 0, the production
probe walks (probe seed 1, 10 realizations, step 0.0025, grid cut at 0.30),
16 sizes N = 30…1000. The harness reproduces production Δθ_c exactly
(MLP α 0.212, SVM α 0.275 vs production 0.21 / 0.28).

`common.py` holds the shared loaders; `cache/` holds the simulated arrays
(gitignored, regenerable by the scripts).

## Meeting notes → what was found

| Note | Test | Result |
|---|---|---|
| Zeros switched between even/odd due to unitary rotation | d01 | True on **Paper A's odd lattice**: every other site is exactly 0, and which half flips with the parity of t. On **our even lattice** there are no parity zeros: the walk is two decoupled copies (from x = −1 and x = +1), so neighbouring sites come in identical pairs, and the pairing shifts by one site with the parity of t_f. All 16 production sizes have odd t_f, so train and probe always share a pattern. |
| Search for zero values deteriorating learning | d04 `lograw`, `logbin40` | Zeros hurt **when they are made into features**: log inputs turn the 10⁻¹⁰–10⁻⁴⁰ tails into large values and Δθ_c becomes non-monotonic (MLP Δθ_c *rises* with t to 0.29; α ≈ 0). On the linear P/P_max scale the zeros are inert: the SVM puts exactly zero weight outside the light cone (d03). Literature search found no general result that zeros hurt SVM/MLP training; one regression paper reports log inputs helping, the opposite of what we see here. |
| SVM pays too much attention to zeros in 2-peak dist | d02, d03, d03b | Picking walks from the set of 10 at the SVM's Δθ_c (N = 30): every walk is plainly two-peaked, but those with deep interference dips are called localized. The SVM weights are spiky in the centre (they imprint fringes of the localized training walks). Splitting w into smooth + fine-scale parts: the fine part carries **38–47 %** of the walk-to-walk score variance, and dropping it moves the SVM crossing **0.0925 → 0.155 at N = 30** and **0.1025 → 0.12 at N = 100** (flatness 0.215, 0.12); no change at N ≥ 300. So details, not zeros as such, pull the small-N SVM values into the delocalized side. |
| Feed raw realizations before averaging / plotting the mean is counterintuitive | d02 | Production already classifies each raw walk and averages the *outputs*; the critical-walk figures then show the *mean P(x)*, which is smooth and looks nothing like what the classifier saw. Single walks are speckle (d02 walk panels). Outputs are 91–99.9 % saturated (0 or 1), so the "mean P(deloc)" is a vote count out of 10. Averaging the 10 walks *before* classifying (d04 `avg10`) changes nothing for the MLP and breaks the SVM rule (see hazard below). |
| mv-log / package to force same # of points, keep shape not details | d04 `bin20`, `bin40`, `smooth` | Mass in M equal bins of x/N (interpolated CDF; same M at every N). Packages that do this kind of shape-preserving downsampling: `tsdownsample` (MinMaxLTTB, LTTB, M4) and `lttb`. They pick representative points for *plotting*; for a probability distribution, plain bin-summing (numpy only, used here) keeps the total mass, which LTTB does not. **Not installed — CLAUDE.md asks before new dependencies.** MLP bin40: α = **0.283 ± 0.009** (seed 0), **0.27 ± 0.02 over 3 seeds** vs raw 0.20 ± 0.02; monotone curve, Δθ_c seed spread halves (4.7 % vs 9.5 %). bin20 gives 0.24, so the bin count is itself a knob. Plain moving-average smoothing does not help (SVM α collapses to ≈ 0). |

## Other parts of the pipeline

1. **SVM optimiser stops after 7 epochs (d08).** Production `SGDClassifier`
   (tol 1e-3, sklearn's n_iter_no_change 5) halts at epoch 7 at every N,
   because the two windows are perfectly separable and the loss hits ~0 in
   the first epoch. Any hyperplane in the wide empty gap between the
   classes scores 100 %, and the probe walks live in that gap. So the
   random seed decides Δθ_c: **α per seed = 0.28, 0.37, 0.11, 0.17, 0.18**
   (mean 0.22 ± 0.09). Run to convergence (tol=None, 3000 epochs), the
   spread collapses: **α = 0.47 ± 0.05 (raw), 0.42 ± 0.02 (bin40)**.
   The seed-0 SVM numbers quoted so far (0.33, 0.47, 0.28) are single draws.
2. **Modified-Huber probabilities are clamped.** sklearn's
   P = (clip(score, −1, 1) + 1)/2 exactly (verified). Median |score| is
   13–90, so almost every probe output is exactly 0 or 1.
3. **`max_confusion` has no tie-break.** When every output is 0 or 1,
   argmin|p − 0.5| ties everywhere and silently returns the first grid
   point (Δθ_c = 0); d04 `svm:avg10` hit this. Production is currently safe
   (no ties in any production SVM file, because averaging 10 walks gives
   non-binary means) but it would fire with one walk per Δθ, which is how
   Paper A reads (Sec. III B: "at each Δθ … the probability distribution
   is obtained").
4. **The localized window is diffusive; the delocalized one is ballistic (d06).**
   rms width of the loc class = 1.70–1.76·√t_f at every N, i.e. 0.32 t_f at
   N = 30 and 0.056 t_f at N = 1000; the deloc class stays ≈ 0.7 t_f. The two
   references the classifier interpolates between move apart with N, so the
   decision boundary drifts with N. At N = 30–50 single "localized" training
   walks are not single-peaked (side peaks at ±0.25 t_f). At N = 1000 the
   MLP is split 50/50 on walks that are obvious domes of half-width 0.5 t_f
   (d02 N = 1000 panel), because its only localized examples are spikes of
   width 0.06 t_f. This is the mechanism behind the 2026-10-22 audit's
   "criterion drifts with N": every non-log MLP representation tracks
   flatness to t_f ≈ 150 and then sits above it (d05).
5. **Lattice choice is not the gap (d04 `sublattice`).** Keeping one of the
   two duplicate sublattices is exactly Paper A's odd-lattice input with the
   fixed zero sites dropped (those sites get zero weight anyway). α: SVM
   0.25, MLP 0.19 — no better than raw.
6. **Checked and clean:** SVM/MLP class order, train/test split, rows sum to
   1, the cached N = 1000 set matches a from-scratch recompute bit for bit,
   probe seeds identical to production.

## Window-scaling test (d07)

> **Correction 2026-12-02:** the converged-SGD SVM used here was still far from
> its optimum. Solved exactly, the SVM's α *does* depend on the windows
> (0.35 → 0.42 → 0.475 for β = 0, 0.3, 0.5). See `../2026-12-02_solutions/README.md`.
> The "Bottom line" below is superseded there.

Windows scaled with t_f as s = (t_f/29)^(−β): deloc [0, 0.03 s], loc
[0.42 s, 0.50 s] (identical to production at t_f = 29; β = 0 is production).
Same probe walks for every β. If a classifier's α follows β, its exponent
comes from the window choice, not the walks. SVM = SGD run to convergence
(d08); seed 0 throughout.

| α (fit error) | β = 0 | 0.3 | 0.5 | 0.7* |
|---|---|---|---|---|
| MLP raw | 0.21 (0.03) | 0.33 (0.03) | 0.33 (0.02) | 0.49 (0.02) |
| MLP bin40 | 0.28 (0.01) | 0.38 (0.01) | 0.41 (0.01) | 0.48 (0.01) |
| SVM converged, raw | 0.44 (0.01) | 0.45 (0.01) | 0.45 (0.01) | 0.19 (0.09) |
| SVM converged, bin40 | 0.44 (0.02) | 0.44 (0.02) | 0.39 (0.03) | 0.29 (0.12) |
| flatness (no classifier) | 0.50 | | | |

\* At β = 0.7 the N = 1000 localized window is [0.035, 0.042], on top of the
transition (flatness 0.0375). That column is contaminated by construction.

- **The MLP's α is set by the windows.** Across valid β it moves
  0.21 → 0.33 (raw) and 0.28 → 0.41 (bin40). No single MLP α can be quoted
  without saying how the windows were chosen. Paper A's 0.32 is inside the
  range reachable by window choice alone.
- **The converged SVM's α is a property of the walks:** 0.44–0.45 for
  β = 0, 0.3, 0.5 on raw input. Its Δθ_c lies on the flatness curve at small
  N (0.21 at t_f = 29, against the production SVM's 0.09) and slightly above
  it at large N. This number sits next to Paper A's IPR (0.46) and our
  flatness (0.50), not Paper A's SVM (0.36 ± 0.04) or Human (0.32).

## Bottom line

The zeros in the meeting notes are not why our classifiers differ from Paper A.
The difference comes from (a) an SVM that is not trained to convergence, so
its α is seed noise between 0.1 and 0.4, and (b) an MLP whose α depends on
the training windows, which is made worse by fixed windows whose localized
class narrows like √t_f. Fit properly, the linear SVM gives a
window-independent α ≈ 0.44, which agrees with the flatness / IPR readings.
That suggests Paper A's 0.32–0.36 may itself depend on their window choices
and seeds; they do not report either. Which fixes to adopt (converged SGD,
binned inputs, window rule) is a research decision.

## Files

| File | What |
|---|---|
| `d01_*` | raw single walks, linear/log, N vs N+1, even vs odd lattice |
| `d02_per_realization_pdeloc_*.png` | per-walk P(deloc) vs Δθ (grey) against the production 10-walk mean |
| `d02_walks_at_dc_{mlp,svm}_N*.png` | the 10 individual probe walks at Δθ_c, each with its own P(deloc) |
| `d03_*` | what predicts the per-walk call at fixed Δθ; SVM weight vectors |
| `d03b_*` | SVM score split into smooth / fine-scale weight parts |
| `d04_*`, `d05_*` | input-representation sweep, α table, log-log plot (seeds 0–2) |
| `d06_training_classes.png` | what the two training classes look like at each N |
| `d07_*` | window-scaling test |
| `d08_svm_convergence.json` | SVM seed dependence, default vs converged SGD |
| `d09_mlp_seed_robustness.json` | MLP raw vs bin40 over seeds 0–2 |
