# figures/

Publication-DPI output, split by topic. New figures are routed here
automatically by `save_figure` in `src/plotting/style.py` (`FIGURE_SECTIONS`,
matched by file-name prefix); a name with no matching prefix lands in
`figures/` itself. Intermediate / diagnostic plots do **not** go here — they
live in `diagnostics/<date>_<topic>/`.

| Folder | What is in it | Made by |
|---|---|---|
| `01_walk_simulations/` | Reference walks (pure, random coins, random translation), spin components, peak vs θ, classical vs quantum | `plot_channels.py`, `legacy_classical_walk.py`, legacy code |
| `02_classifier_validation/` | Phase-1 classifier checks on the two extreme regimes | `train_mlp.py`, `train_svm.py` (`--save`) |
| `03_mlp_evolution/` | Full-evolution MLP, time-resolved critical point | `train_mlp_evolution.py`, `plot_evolution_accuracy_scaling.py` |
| `04_critical_vs_time/mlp/`, `svm/` | Δθ_c vs t_f, linear and log-log | `plot_critical_vs_time.py`, `plot_critical_loglog.py` |
| `04_critical_vs_time/comparison/` | MLP/SVM/flatness side by side, α table | `plot_critical_loglog.py` |
| `05_critical_walks/mlp/`, `svm/` | The probe walks at each Δθ_c (visual check) | `plot_critical_walks.py` |
| `06_training_windows_and_audit/` | Delocalized-window scan, 2026-10-22 audit | `scan_delocalized_window.py`, audit |

File-name suffixes identify the run:

| Suffix | Run |
|---|---|
| *(none)* | 1800 samples, deloc window [0, 0.01], loc [0.42, 0.50], seed 0 |
| `_samples3000` | 3000 samples, deloc [0, 0.01] |
| `_deloc0.03` | 1800 samples, deloc [0, 0.03] (current production window) |
| `_flat` | walks at the classifier-free flatness estimate instead of Δθ_c |

Moved 2026-12-01 from the flat `figures/` layout (`git mv`, history kept).
Older notes in `notes/PROGRESS.md` cite the pre-move flat paths; the file
names are unchanged, only the folder.
