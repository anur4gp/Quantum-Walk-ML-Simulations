# CNN benchmark 2026-12-07

Same protocol as the SVM/MLP diagnostics (production windows, 1800 samples, production probe
walks, 16 sizes, Paper A rule + interpolated crossing). Production code unchanged.

## Setup checks
- `tests/test_cnn.py` 8/8; same seed reproduces bit for bit.
- Even lattice is fine (no padding, so Paper A's odd-size kernel argument is moot).
- **Cost:** Paper A widths (first layer = 2N filters) scale ~N^2.8: 16 s at N=100, ~6 min at
  N=300, ~3 h estimated at N=1000 per fit. Fixed widths (`bottom_up_filters(4, top=64)`, our
  choice) were used for all 16 sizes; Paper A widths were run to N=200 (no L2) and N=300 (L2) to
  confirm they give the same Δθ_c (within ~0.005).

## Results (fixed widths unless stated)
| Config | α | seed spread | saturated |
|---|---|---|---|
| Paper A recipe (no L2, 10 epochs), 3 seeds | 0.14 ± 0.01 | 1.8 % | 90 % |
| no L2, 40-bin input | 0.13 | 3.2 % | 94 % |
| no L2, 50 epochs | 0.12 | – | 93 % |
| **L2 = 0.01**, 3 seeds | **0.36 ± 0.02** | 0.9 % | 80 % |
| **L2 = 0.1**, 3 seeds | **0.37 ± 0.01** | 0.8 % | 19 % |
| L2 = 0.1, Paper A widths (N ≤ 300) | 0.37 | – | 12 % |
| L2 = 0.1, deloc [0, 0.01] | 0.395 | – | |
| L2 = 0.1, loc [0.30, 0.40] | 0.36 | – | |
| Paper A Table I CNN | 0.39 ± 0.07 | | |

Without L2 the CNN calls clearly domed walks delocalized up to Δθ ≈ 0.11 at every large N
(Δθ_c almost flat in N). Not a texture effect (binning doesn't help), not under-training
(50 epochs doesn't help): it is the same under-regularized boundary as the MLP, and L2 fixes it.
Paper A applied L2 = 0.01 to the CNN for random translation only.

At N = 1000 the three fixed classifiers agree: SVM 0.0549, MLP 0.0548, CNN 0.0532.
Figure: `c3_critical_walks_svm_mlp_cnn.png`.
