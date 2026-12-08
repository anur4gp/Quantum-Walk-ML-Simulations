# Progress log

Engineering log: what was built, what worked, what didn't, what broke on the
way, and what is still open. The *scientific* record — definitions, methods,
numbers, tables — lives in [`project_reference.tex`](project_reference.tex).
Keep them separate: this file is for the reasoning and the dead ends, that
one is for things that end up in the thesis.

Newest session at the top.

---

## 2026-12-07 — CNN benchmark

`diagnostics/2026-12-07_cnn/README.md`. Paper A's CNN recipe (no L2, 10 epochs) gives α = 0.14
(Δθ_c nearly flat in N). Adding L2 (0.01 or 0.1) gives **α = 0.36–0.37**, seed spread < 1 %,
window choices 0.36–0.40 (Paper A CNN 0.39 ± 0.07). Fixed conv widths used for all sizes because
Paper A's 2N-filter widths cost ~3 h per fit at N = 1000; checked equal up to N = 300. All three
fixed classifiers now agree (Δθ_c at N = 1000: 0.055 / 0.055 / 0.053). Figure:
`c3_critical_walks_svm_mlp_cnn.png`.

---

## 2026-12-02 — fixes tested: exact SVM, regularised MLP

Details: `diagnostics/2026-12-02_solutions/README.md`, figure `e4_summary.png`.
Production code unchanged (proposals only).

- **Exact SVM** (Paper A's modified-Huber + L2 objective solved to its minimum
  with L-BFGS, no seed): production windows give **α = 0.354 ± 0.010** (Paper A
  SVM 0.36 ± 0.04). Production SGD sat 200–3000× above the optimum.
- **MLP with L2 = 0.1** (Paper A 1e-3): seed-independent (0.4 % spread), α =
  **0.352 ± 0.009** on 40 bins, 0.369 raw. It agrees with the exact SVM.
- Fixed-window choices move α within 0.31–0.38 for both. Windows shrinking with
  t push it to 0.42–0.49. **Correction to 12-01:** the converged-SGD SVM's
  "window independence" was an SGD artefact.
- Interpolated crossing and 30 probe walks: ≤ 0.01 change (keep the
  interpolation; it removes the max_confusion tie hazard).
- Paper A Fig. 4(b)'s N = 100 crossing (0.205) is reproduced only with a deloc
  window reaching ~0.15, past the transition; with deloc ≤ 0.06 we get
  0.128–0.139 whatever the loc window.

---

## 2026-12-01 — meeting-note diagnostics (zeros, raw realizations) + figures reorganised

Full write-up, scripts and every intermediate plot:
`diagnostics/2026-12-01_zeros_and_pipeline/README.md`. Nothing in `src/qw`,
`src/models`, `src/data` or `src/analysis` changed; production numbers are
untouched.

### Meeting notes

- **Zeros / even-odd switching.** Real on Paper A's odd lattice (half the
  sites exactly 0, the half flips with t parity). Our even lattice has no
  parity zeros: it is two decoupled copies of the walk, so neighbouring sites
  come in identical pairs. Dropping one copy (= Paper A's odd-lattice input)
  does not change α. Zeros only hurt when amplified: log inputs wreck both
  classifiers.
- **"SVM pays attention to zeros in the 2-peak dist."** What it actually keys
  on at small N is fine interference detail: the fine-scale part of its
  weights carries ~40 % of the walk-to-walk score variance and drags Δθ_c
  from 0.155 to 0.0925 at N = 30.
- **Raw realizations / plotting the mean.** Production already classifies raw
  walks; the critical-walk figures show the mean P(x), which the classifier
  never saw. Outputs are 91–99.9 % saturated, so P(deloc) is a 10-vote count.
- **Fixed number of points, keep shape not details.** 40 equal bins in x/N:
  MLP α 0.20 ± 0.02 → **0.27 ± 0.02** (3 seeds), monotone, half the seed
  scatter. 20 bins gives 0.24, so the bin count is a knob.

### Found beyond the notes

1. **SVM SGD stops at epoch 7** (tol 1e-3, separable data). α per
   random_state: 0.28, 0.37, 0.11, 0.17, 0.18. Run to convergence:
   **0.47 ± 0.05 raw, 0.42 ± 0.02 bin40**. All SVM α quoted before today are
   single seeds of an unconverged fit.
2. **Localized training class is diffusive** (width 1.7·√t_f; 0.32 t_f at
   N = 30, 0.056 t_f at N = 1000) while the delocalized class is ballistic.
   Mechanism for the audit's criterion drift: at N = 1000 the MLP is 50/50 on
   obvious domes of half-width 0.5 t_f.
3. `max_confusion` silently returns grid[0] when outputs are all 0/1 (latent
   in production; would fire with one walk per Δθ).
4. **Window-scaling test** (windows ∝ (t_f/29)^−β, β = 0, 0.3, 0.5): the MLP's
   α follows the windows (raw 0.21 → 0.33, bin40 0.28 → 0.41). The converged
   SVM's does not: **0.44–0.45** at every valid β, lying on the flatness curve
   at small N. (Superseded 12-02: solved exactly the SVM is window-dependent.) So the converged linear SVM gives a window-independent
   α ≈ 0.44 (near Paper A IPR 0.46, our flatness 0.50); the MLP number is
   a function of the window choice. Fix choices are open for the user and
   Dr. Chien.

### Figures folder

Split into `01_walk_simulations/` … `06_training_windows_and_audit/` with
`git mv`; index in `figures/README.md`. `save_figure` now routes by file-name
prefix (`FIGURE_SECTIONS` in `src/plotting/style.py`), so every script still
saves to the right place without edits; unknown names land in `figures/`.
Path references updated in `style.py`, `tests/test_walk.py`,
`configs/pure_vs_random.json`, `notes/MLP notes.md`. Entries below this one
cite the old flat paths (same file names). Suite: 181 passed.

---

## 2026-10-22 (later) — full audit of the classifier pipeline, nothing fixed yet

Paper A is now readable (macOS PDFKit via `swift`; no PDF tools are installed).
Its text and Figs. 1, 4, 5, 6 were checked against our pipeline.

### Clean (checked, no problem found)

- Walk: the coin matrix, a fair θ0 ± Δθ choice once per step for the whole
  lattice, coin then translate. All of it matches Paper A Sec. II word for word.
  181 tests pass.
- Our flatness value (0.0525 at t_f = 499, 0.0375 at 999) matches Paper A's
  Fig. 6(a) Human points (≈ 0.05 at 490, ≈ 0.04 at 1000), so the simulator
  agrees with their manual reading. Their Fig. 1(b) example (0.035 at N = 490)
  matches our walks at ≈ 0.05 instead; it looks illustrative, not their
  per-size reading.
- Data: labels match the windows, classes are 1500/1500, no duplicate seeds,
  no overlap between training and probe seeds, every row sums to 1.
- Classifier construction matches the spec. Architecture and normalization
  variants do not change the behaviour below (`scripts/audit_classifier_variants.py`,
  `notes/audit_classifier_variants.json`).

### Problems found (ranked)

1. **The classifiers' criterion drifts with N.** Relative to the flatness
   value, the MLP crosses 0.5 at ≈ 0.8× at t = 29 and ≈ 1.9× at t = 999; the
   SVM at ≈ 0.5× and ≈ 1.1× (`figures/audit_pdeloc_rescaled.png`). A ~2× drift
   over a 33× range of t costs ~0.2 in α, which is the gap we see. It persists
   for every MLP seed, hidden-layer size and normalization setting, so it is
   not a construction bug. Likely cause (inference, untested): the training
   windows are fixed in absolute Δθ while the transition moves ~ t^-0.5. At
   t = 29 the localized window is 2× the transition; at t = 999 it is 12×.
   Paper A's Fig. 4(b) (N = 100: P(deloc) = 1 up to Δθ ≈ 0.1, crossing at
   0.205) suggests their windows were not the same as ours.
2. **The size range is not Paper A's.** Their fits use dense t ≈ 75–1000
   (≈ 100+ sizes); ours uses 16 sizes from t = 29. Refit over t = 75–500, the
   MLP's α is **0.06–0.08**: the 0.21–0.23 rests on t = 29–59.
3. **Single-seed noise is large.** The MLP's random_state alone moves
   Δθ_c by ±15–20%; the SVM's moves it from 0.07 to 0.04 at N = 400. One seed
   per size means the quoted α errors are too small.
4. **Outputs are saturated.** 95–100% of per-walk outputs are < 0.05 or
   > 0.95, so mean P(deloc) over 10 probe walks is a 10-vote count. The SVM's
   "maximal confusion" at N = 300–800 sits at a step that misses 0.5 by
   0.1–0.2. Paper A's Fig. 4(b) SVM curve is gradual.

Nothing changed in `src/`; the next step is the user's call on which of these to address.

---

## 2026-10-22 — wider delocalized window, flatness estimate, CNN playground

### Delocalized window [0, 0.01] -> [0, 0.03]

`scripts/scan_delocalized_window.py` (scan seed 2, 10 walks per point) walks the
upper end u up from 0.01 in 0.005 steps at every lattice. N = 1000 is the binding
size: two-peaked through 0.03, flat at 0.035–0.04, central dome from 0.045.
The window stops three steps short: **[0, 0.03]**. Figure:
`figures/delocalized_window_scan.png`, ratios in `notes/delocalized_window_scan.json`.

Re-run of `plot_critical_vs_time.py` (MLP and SVM, 1800 samples, seed 0, probe
seed 1, loc window unchanged [0.42, 0.50]). New outputs carry a `_deloc0.03`
suffix; the [0, 0.01] files are untouched.

| | α, [0, 0.01] | α, [0, 0.03] |
|---|---|---|
| MLP | 0.23 ± 0.03 | 0.21 ± 0.03 |
| SVM | 0.33 ± 0.06 | 0.28 ± 0.04 |
| Flatness estimate (no classifier) | — | 0.497 ± 0.005 |

- **The window was not the MLP's problem.** Its Δθ_c moved by at most one or two
  grid steps at every N, and the walks at its Δθ_c for N ≥ 500 are still central
  domes (`figures/mlp_critical_walks_deloc0.03.png`). It scores the flat walks
  at P(deloc) = 1.00, so it is detecting "dome present", not "two peaks gone".
- **The SVM moved toward the transition at large N.** For N ≥ 500 it reads
  0.040–0.0425, against 0.0375–0.0525 from flatness, and its walks there are
  flat (`figures/svm_critical_walks_deloc0.03.png`).

### Flatness estimate ("my pick" of the transition)

`qw.observables.edge_to_center_ratio`: mean P(x) over 0.5 ≤ |x|/(t_f cos θ0) ≤ 1
divided by mean P(x) over |x|/(t_f cos θ0) ≤ 0.25, on the realization-mean of
the probe walks. Δθ_flat = the first grid point after which the ratio stays ≤ 1.
It is computed on the same probe walks as the classifiers (field
`delta_theta_flat` in the results JSON). The walks it selects look flat by eye
for N ≥ 100 (`figures/mlp_critical_walks_deloc0.03_flat.png`); N = 30 is too
small to call. **This is our criterion, not Paper A's.** It is a flatness
reading like IPR, and it lands next to IPR (0.46) rather than Human (0.32).
Paper A's N = 490 example calls 0.035 critical; flatness gives 0.0525 at
t_f = 499. So Paper A's eye calls the transition earlier, while the edge peaks
are still visible.

### CNN

`src/models/cnn.py`, Keras, Classifier contract, tests in `tests/test_cnn.py`.
Widths: `top_down_filters` (Paper A: 2N+1 then halve) or `bottom_up_filters`
(start from the 2-node output and climb a geometric / linear / power / custom
ladder to `top`, the RUSIS `np.geomspace(t_min, t_max, M)` idea). Playground:
`scripts/train_cnn.py` (edit `CNN_CONFIG`; `--compare --probe`). Our choices,
not Paper A's: ReLU, no pooling, Adam 1e-3, batch 32, dropout 0.5 after every
conv layer and 0.2 before the dense layer.

N = 100, `--compare --probe`, new window: every layering has test accuracy 1.0;
Δθ_c is 0.1525 top-down (200,100,50,25; 89k params) vs 0.14–0.1525 for the
bottom-up ladders (3.7k–69k params). Flatness gives 0.12.

Suite: 181 passed.

---

## 2026-09-22 — comment diet across the codebase

No behaviour changed. Docstrings and comments were cut back to one or two
lines: what a function computes and the paper section it comes from, plus a
comment only where the code would otherwise be misread. Docstring lines across
`src/`, `scripts/` and `tests/` went 941 -> 563; comment lines 246 -> 220.

The reasoning that was living in module docstrings already exists in
`CLAUDE.md`, `project_reference.tex` and this log, so it was duplicated in
three places and drifting. Kept in the code: paper-section citations, the
class-order check in both `predict_proba`s, the P_max mode note in
`preprocess.py`, the `usable_from` gate rationale, and the placeholder-window
warnings in both training scripts.

Also: printed caveat paragraphs in the scripts were shortened to one or two
lines each (same warnings, fewer words); `_wrap` in `train_mlp.py` was dropped
for a direct `textwrap.wrap` call; the unused `evolve` import was removed from
`tests/test_walk.py`; README's test count is now 172 and the run list includes
`train_mlp_evolution.py`.

Suite still **172 passed**, and `train_mlp.py --regime quick`,
`train_svm.py`, `train_mlp_evolution.py --quick` and `legacy_classical_walk.py`
were re-run and print the same numbers as before (`MoI/N^2 = 0.293128` at
N=50, classical alpha 1.0000, quantum 1.9851).

---

## 2026-09-17 — full-evolution MLP, time-resolved critical point

Follows the `CNN test` note: *"MLP full evolution dist (see if it can catch
transition) / get dist from 3 types of walks and putting them into MLP for
initial classification / get time point for critical point."*

This is the first thing in the project that touches the **intermediate
regime** — a critical point cannot be read off the two extremes. Phase 1's
sequencing is otherwise intact: no scaling fits, no N sweep, no Table I
comparison.

### Built

| Thing | Where | State |
|---|---|---|
| Trajectory driver, `P(x,t)` for one walk | `src/qw/walk.py`, `run_walk_trajectory` | done |
| Space-time dataset + unlabelled probe sweeps | `src/data/evolution.py` | done |
| `P_max = 1` for space-time samples | `src/data/preprocess.py`, `normalize_pmax_evolution` | done |
| Sec. 7.4 rules (both, plus a robustness variant) | `src/analysis/critical.py` | done |
| Vectorised MoI over a trajectory | `src/qw/observables.py`, `moment_of_inertia_series` | done |
| Training / sweep CLI | `scripts/train_mlp_evolution.py` | done |
| Tests | `tests/test_evolution.py`, `tests/test_critical.py` | done, green |

Full suite: **172 passed** (was 117). Everything is additive — no existing
function was changed.

### What the run was

`python3 scripts/train_mlp_evolution.py --save-results notes/mlp_evolution_results.json`,
4m30s. `N=80` (161 sites, 80 steps, odd lattice), 1800 samples, 80/20 split,
sim seed 0, probe seed 1, `random_state=0`, `max_iter=400`, Paper A
`(400,200,100,50)` / `alpha=1e-3`, space-time normalisation `slice`. Probe
sweep 25 control values x 40 realisations over each channel's full range.
**Training windows are still the placeholders from `scripts/train_mlp.py`** —
every critical value below is conditional on them.

### Three quantities, deliberately kept apart

- **onset time** — first step from which the two *training windows* are
  separable. A property of the classifier.
- **critical control value** — Sec. 7.4 MLP rule (first probe point with
  `P(deloc) < 0.5`), computed at every time step so it can be watched drift.
- **crossover time `t_c`** — the same rule read along the *time* axis at fixed
  randomness. This is the "time point for the critical point": localization
  needs time to set in, so a walk in the transition region reads delocalized
  early and localized late.

### Results

| Channel | full evol. test | snapshot test | onset t | critical at t=N | `t_c` range | MoI `t_c` range |
|---|---|---|---|---|---|---|
| `discrete_coin` | 1.0000 | 1.0000 | 2 | Δθ = 0.1527 | 2–52 | 6–69 |
| `continuous_coin` | 1.0000 | 1.0000 | 2 | Δθ_M = 0.2618 | 2–79 | 17–72 |
| `random_translation` | 1.0000 | 1.0000 | 7 | P_r = 0.1250 | 7–79 | 3–74 |

`t_c` is the sustained variant (see below). The MoI column is the manual
comparator of CLAUDE.md Sec. 2.5 computed on the *same* probe walks — a
different estimator, not a second opinion from the same method.

### What worked

- **The trajectory is the same walk.** `run_walk_trajectory`'s final slice is
  *bitwise* `run_walk`'s output at the same seed, and the evolution dataset's
  last time slice is bitwise `make_dataset`'s feature matrix. Both are tested.
  That is what lets the snapshot baseline and the full-evolution model be
  compared on one simulation rather than two.
- **`t_c` decreases monotonically with randomness strength**, which is the
  physically expected shape and is reproduced independently by the MoI
  comparator on all three channels. That agreement is the main reason to
  believe the number at all.
- **Per-slice normalisation is the right default.** The peak of `P(x,t)` decays
  as the walker spreads, so global `P_max = 1` is set by the first few steps,
  when the walker is still nearly a delta function, and crushes the late-time
  slices — exactly where the signal is. Kept `global` and `none` as flags so
  this is checkable rather than asserted.

### What didn't work / had to be changed

- **The Sec. 7.4 rule is nonsense on an untrained model.** First attempt
  reported `t_c = 1` for *every* randomness strength including `Δθ = 0`. A
  model trained on `t=1` snapshots has almost no signal, its probe curve is
  arbitrary, and "first point below 0.5" dutifully reports the first step.
  Fixed with an explicit gate (`usable_from`): a time step is readable only
  once the model both separates the training windows **and** calls the weakest
  probe randomness delocalized, which is ground truth rather than a fit.
  Earlier steps come back NaN and are shaded out on the figures.
- **The plain rule still saturates at the gate boundary for strong
  randomness.** At large `Δθ` the reported `t_c` sits at the first readable
  step for all three channels. This is *not* a bug to filter away: at 2–7 steps
  nothing is localized, the walker is a few sites wide. The two training
  windows differ in coin angle as well as in localization, so an early snapshot
  is separable on coin-angle shape alone. **Separability is necessary for a
  reading, not sufficient for it to be about localization.** The sustained
  variant (first crossing the curve never returns from) is what gives the
  monotonic `t_c` in the table; the plain Sec. 7.4 rule is reported alongside
  it, not replaced.
- **Grid saturation, again.** Every accuracy in the table is 1.0000, including
  the full-evolution model down to `T = 20` steps of history. Same story as the
  2026-09-08 session: the extreme windows are trivially separable and this
  proves only that the pipeline works. The full evolution does **not** buy
  accuracy — it was never going to; what it buys is the time axis.

### Observations worth following up

- **The critical value drifts in opposite directions by channel.** As
  observation time grows, `discrete_coin` and `random_translation` drift
  *down* (0.28 → 0.15 and 0.19 → 0.125 of range) while `continuous_coin`
  drifts *up* (0.09 → 0.26). If that survives a seed sweep it is a real
  asymmetry between the two coin channels, and it bears on the exponent
  differences in Paper A Table I. **Not yet checked against a second seed.**
- **`random_translation` behaves differently and it shows in the time domain.**
  Its onset is 7 steps rather than 2, its `P(deloc)` vs `t` curves are
  strongly non-monotonic (at `P_r = 0.167` the curve crosses 0.5 repeatedly
  between t≈10 and t≈80), and its MLP `t_c` saturates at 7 while the MoI
  comparator keeps falling to 3–4. This is the known-hard channel of
  CLAUDE.md Sec. 3 appearing in a place Paper A did not look. It is the most
  promising thread here.
- The window-squeeze diagnostic from 2026-09-08 put the MLP's confusion band
  at `Δθ ≈ 0.23–0.25` (N=80); the probe crossing here gives `Δθ_c = 0.1527`.
  Different estimators, not contradictory — but worth understanding why they
  differ before either is quoted.

### Open / next

- [ ] **Seed sweep.** Every number above is one seed (sim 0, probe 1,
      sklearn 0). No error bars. This is the first thing to fix.
- [ ] Training windows are still placeholders. Research decision for you and
      Dr. Chien (CLAUDE.md Sec. 6, Sec. 9).
- [ ] The coin-angle contamination at early times deserves a cleaner
      treatment than a gate — e.g. training windows matched in `theta_0`.
- [ ] `--norm global` and `--norm none` not yet run; the claim that per-slice
      is better is reasoned, not measured.
- [ ] Nothing here is comparable to Paper A Table I (Paper A classifies
      final-time distributions). Do not put it in that table.
- [ ] Carried over: compile `project_reference.tex`; CNN still spec-only;
      `.npz` caching still not built (now more relevant — the probe sweeps
      re-simulate every run).

---

## 2026-09-08 — classical walk sim, MLP classifier, grid search, reference sheet

Phase 1 (CLAUDE.md §10). Nothing here touches the transition regime.

### Built

| Thing | Where | State |
|---|---|---|
| Classical random walk sim + comparison figures | `scripts/legacy_classical_walk.py` | done |
| MLP classifier, Paper A architecture | `src/models/mlp.py` | done |
| Named `GridSearchCV` grids | `src/models/mlp.py`, `PARAM_GRIDS` | done |
| Regime-driven training/tuning CLI | `scripts/train_mlp.py` | done |
| MLP test suite (24 tests) | `tests/test_mlp.py` | done, green |
| LaTeX reference sheet | `notes/project_reference.tex` | done, **not compiled** |

Full suite: **117 passed** (was 93 before this session).

### What worked

- **Classical walk as an exact binomial** rather than Monte Carlo. `P(x) =
  Binom(N, 1/2)[(x+N)/2]` on the reachable sites, zero elsewhere. No sampling
  noise, instant at any `N`, and it lands on the same odd lattice as
  `qw.walk.lattice_positions`, so the two curves are directly comparable site
  by site. The Monte Carlo path is still there behind `--mc` as a visual
  sanity overlay; at 20k walkers the dots sit on the exact curve.
- **The spreading figure is a free correctness check on the QW code.** Fitting
  `MoI ~ N^alpha` gives 1.996 (quantum) and 1.000 (classical) against the
  expected 2 and 1, and `MoI/N^2 = 0.29290` at `N=300, theta=pi/4` reproduces
  `1 - 1/sqrt(2) = 0.29289` to five digits. That is the textbook Hadamard-walk
  variance coefficient, so the evolution driver is right and not just
  plausible-looking.
- **Subclassing `BaseEstimator`/`ClassifierMixin`** on the MLP wrapper. This
  was the thing that made the PI's `GridSearchCV` request work cleanly: the
  wrapper is clonable, so the grid can tune `normalize` (the `P_max = 1` flag)
  as just another hyperparameter alongside `alpha` and the layer sizes,
  instead of needing a `Pipeline` with a `FunctionTransformer` wrapped around
  it. It still satisfies the plain `Classifier` protocol in `models/base.py` —
  checked by a test.
- **Regimes as a dict at the top of the script.** `--list` prints them,
  `--regime NAME` runs one, `--all` runs every one and prints a summary table.
  Adding a testing regime is one dict entry and nothing else.
- **Speed is a non-issue.** 1800 walks at `N=80` simulate in ~1.1 s; the
  400-200-100-50 net converges in 16–30 iterations, ~0.2 s. A 9-point grid at
  3-fold CV is 3 s. Iterating on this is essentially free, which was not the
  expectation going in.

### What didn't work / had to be changed

- **First comparison figure was unreadable.** Plotting every lattice site
  draws both curves as combs, because half the sites are unreachable by parity
  after `N` steps. The existing reference figures (`Total_probabilities.png`)
  do exactly this and it is fine for a single QW curve, but overlaying a
  classical Gaussian on top of it turned into a solid black block. Fixed by
  plotting the reachable sub-lattice by default, with `--all-sites` to get the
  old convention back. **This is a plotting choice only** — every observable
  is still computed on the full lattice.
- **Grid search on Phase-1 data measures nothing.** Every point of the
  3×3 architecture × alpha grid scores CV accuracy exactly `1.0000`, std
  `0.0000`. This is not a bug and not a surprise in hindsight — at the two
  extreme regimes the problem is one-peak vs two-peak, which everything
  solves — but it does mean *hyperparameter tuning cannot be completed in
  Phase 1*. The script now detects a saturated grid (score spread < 0.005) and
  says so in the output rather than letting a meaningless "best params" line
  stand unqualified. Real tuning has to wait for a transition-regime score to
  select on, i.e. Phase 2.
- **Worked around, not solved: needed a grid that discriminates.** Added a
  `stress` regime whose two windows are squeezed until they nearly touch, so
  the grid has something to rank. It is labelled DIAGNOSTIC ONLY in the
  script, because those windows straddle the transition and would corrupt any
  critical-value estimate. Do not let it leak into a results table.

### Problems hit along the way

- **`sklearn`'s binary MLP is not literally Paper A's network.** Paper A
  (CLAUDE.md §7.2) specifies a 2-neuron output layer.
  `sklearn.neural_network.MLPClassifier` uses a *single* logistic output unit
  for a binary problem. Equivalent up to reparametrization, and
  `predict_proba` still returns `(n, 2)` as the contract requires, so this is
  cosmetic — but it is a real difference from the paper's figure and is
  documented in the module docstring and in the reference sheet. Worth one
  sentence in the thesis methods section. The CNN, being Keras with a genuine
  2-neuron softmax, is where this can be checked if it ever matters.
- **Paper A does not pin the optimizer.** Layer sizes and `alpha` are
  specified; solver, learning rate, batch size, and iteration count are not.
  Those keep sklearn defaults and are exposed as constructor arguments. Any
  number that depends on them is *our* choice, not a paper value — flagged in
  the docstring so it does not get cited as one.
- **Repo reality vs `CLAUDE.md` §5.** Two mismatches, neither touched:
  - The venv is **Python 3.9.6**, but `CLAUDE.md` §8 and the README say 3.11+.
    Everything written this session uses `from __future__ import annotations`
    and runs on 3.9, so nothing is broken, but the stated floor is not what is
    installed.
  - `notes/` is a **new top-level directory**, not in the §5 layout. The
    reference sheet and this log had nowhere else sensible to live.
- **Could not compile the LaTeX.** No `pdflatex`/`xelatex`/`latexmk`/`tectonic`
  on this machine. `project_reference.tex` was instead checked
  programmatically: 38 balanced environments, 481 balanced braces, 22 `\ref`s
  all resolving to defined labels, no duplicate labels, 28 named blocks all
  paired, and no unescaped `_ # &` in text mode. It uses only `amsmath`,
  `amssymb`, `booktabs`, `longtable`, `geometry`, `hyperref`, `xcolor`, so it
  should build on any standard MacTeX install — but **it has not actually been
  built, so compile it once before relying on it.**

### Preliminary results

All from `scripts/train_mlp.py`, architecture `(400,200,100,50)`,
`alpha=0.001`, `P_max=1` normalization on, `random_state=0`, 80/20 split,
simulation seed 0. Windows are the placeholders in that script's `REGIMES`.

| Regime | Channel | N | Samples | Train | Test |
|---|---|---|---|---|---|
| `discrete_coin` | discrete | 80 | 1800 | 1.0000 | 1.0000 |
| `discrete_coin_narrow` | discrete | 80 | 1800 | 1.0000 | 1.0000 |
| `discrete_coin_wide` | discrete | 80 | 1800 | 1.0000 | 1.0000 |
| `continuous_coin` | continuous | 80 | 1800 | 1.0000 | 1.0000 |
| `random_translation` | random transl. | 80 | 1800 | 1.0000 | 1.0000 |
| `quick` | discrete | 40 | 400 | 1.0000 | 1.0000 |
| `large_lattice` | discrete | 300 | 600 | 1.0000 | 1.0000 |

**These numbers prove the pipeline works and nothing else.** Paper A says as
much for the SVM (§III B 1) and it applies identically here.

**Window squeeze (600 samples, seed 0, `discrete_coin`, N=80).** Test accuracy
stays at exactly 1.0000 until the two windows nearly touch:

| deloc window | loc window | test acc |
|---|---|---|
| [0, 0.20] | [0.30, θ₀] | 1.0000 |
| [0, 0.22] | [0.28, θ₀] | 0.9917 |
| [0, 0.24] | [0.26, θ₀] | 0.9667 |

So the band the MLP cannot separate sits near Δθ ≈ 0.23–0.25 at N=80.
**This is a diagnostic, not a critical value** — the confusion-point rules of
CLAUDE.md §7.4 have not been applied. Do not quote it as Δθ_c.

**Coarse grid on the `stress` regime** (the only Phase-1 setting where the
grid discriminates at all): Paper A's `(400,200,100,50)` ranks first at
CV 0.9583 ± 0.0106, against 0.9542 ± 0.0118 for `(100,50)`. Error bars
overlap almost entirely — consistent with Paper A's choice, not evidence for
it.

### Observations

- The MLP's first-layer sensitivity (per-site ‖W₁‖₂) is near zero on the
  unreachable parity sites and peaks near the ballistic edge, |x| ≈ 65 at
  N=80. The network keys on the edge of the light cone, which is the
  physically right feature. It is a *sensitivity*, not a decision boundary —
  unlike the linear SVM's weights it cannot be read directionally, and the
  plot panel says so.
- `random_translation` scoring 1.0000 is **not** the suspicious case CLAUDE.md
  §9 warns about. At p_r ≈ 0 vs p_r ≈ 0.5 the classes are genuinely easy. The
  known MLP/CNN failure is a transition-regime effect driven by the three-peak
  structure, so it cannot show up until Phase 2. Noting this so a clean
  Phase-1 number is not read as the problem being absent.

### Open / next

- [ ] **Compile `project_reference.tex` once** to confirm it builds.
- [ ] Training windows are still the placeholders inherited from
      `configs/svm_*.json`. Choosing them is a research decision for you and
      Dr. Chien (CLAUDE.md §6, §9) — every accuracy above is conditional on
      them.
- [ ] CNN (`src/models/cnn.py`) is still spec-only.
- [ ] `.npz` caching in `src/data/generate.py` still not built. Cheap at these
      sizes; will matter at N=1000.
- [ ] Sample-size sensitivity check (Paper A Fig. 4(a),(c)) not yet run.
- [ ] Re-run the grids once Phase 2 gives a transition-regime score to select
      on. Tuning against Phase-1 accuracy is not measuring anything.
