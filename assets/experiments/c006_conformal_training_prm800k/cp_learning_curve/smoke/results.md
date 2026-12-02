# cp_learning_curve

Cross-entropy from scratch for 12 epochs on nested subsets of the 6 training problems (30 traces): 20%, 50%, 80% of the problems, each the first k problems of one fixed permutation (seed 0) with all their traces, so a smaller subset lies inside every larger one and no problem is split. Each subset has its own standardisation statistics. Seed 0; validation, calibration and test splits unchanged. Epochs count from 1.

**Selection.** *Best* is the epoch with the lowest validation cross-entropy (ties: the earliest), one checkpoint per run, the same at every α; its sets are still calibrated at each α. Secondary columns: *highest val. top-1* (ties: the earliest) and *best by val. set size*, the epoch with the lowest calibrated relative set size on validation at the table's α (two fixed halves of the validation split). *Last* is the final epoch. Test: calibrated on the calibration split at the table's α, evaluated on the test split. Top-k: share of test traces whose true step is among the k highest-scored steps, at that checkpoint.

*95% interval* of test coverage: percentile interval over 1,000 bootstrap resamples of the test problems (seed 0; all traces of a drawn problem are kept); the calibrated threshold is held fixed, so the interval is the spread due to the test problems only.

A smaller subset gets fewer optimiser steps per epoch (batch 8), so the same 12 epochs are fewer updates; the convergence table gives the steps per epoch.

The 100% rows are read from `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/smoke/results.json` (cp_ce_converged, all training traces).

## Recipe, qwen3_5_9b

| Scorer | Peak learning rate | Schedule | Weight decay | Input dropout | Epochs | Same recipe as the 100% point |
| --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 0.001 | constant | 0.5 | 0.3 | 12 | yes |
| 1-layer Transformer | 0.001 | constant | 0.5 | 0.3 | 12 | yes |
| linear probe | 0.001 | constant | 0.5 | 0.3 | 12 | yes |

## α = 0.05, target coverage 0.95, qwen3_5_9b

| Scorer | Training problems | Training traces | Best epoch (lowest val. loss) | Test rel. size, best | Test rel. size, last | Test rel. size, highest val. top-1 (epoch) | Test rel. size, best by val. set size (epoch) | Test coverage, best (95% interval) | Test coverage, last (95% interval) | Top-1 / 3 / 5 / 8, best | Top-1 / 3 / 5 / 8, last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 1 (20%) | 2 | 1 | 1.000 | 1.000 | 1.000 (1) | 1.000 (1) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.000 / 0.111 / 0.222 / 0.556 | 0.000 / 0.444 / 0.778 / 0.778 |
| per-step MLP | 3 (50%) | 16 | 9 | 1.000 | 1.000 | 1.000 (12) | 1.000 (1) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.000 / 0.667 / 0.889 / 0.889 | 0.111 / 0.333 / 0.667 / 1.000 |
| per-step MLP | 5 (80%) | 28 | 5 | 1.000 | 1.000 | 1.000 (10) | 1.000 (1) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.444 / 0.778 / 0.778 / 0.778 | 0.222 / 0.556 / 0.556 / 0.778 |
| per-step MLP | 6 (100%) (cp_ce_converged) | 30 | 4 | 1.000 | 1.000 | 1.000 (5) | 1.000 (1) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.444 / 0.778 / 0.889 / 1.000 | 0.556 / 0.667 / 0.667 / 0.889 |
| 1-layer Transformer | 1 (20%) | 2 | 1 | 1.000 | 1.000 | 1.000 (5) | 1.000 (1) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.111 / 0.111 / 0.444 / 0.556 | 0.000 / 0.222 / 0.444 / 0.889 |
| 1-layer Transformer | 3 (50%) | 16 | 4 | 1.000 | 1.000 | 1.000 (5) | 1.000 (1) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.000 / 0.444 / 0.778 / 0.889 | 0.000 / 0.444 / 0.778 / 0.778 |
| 1-layer Transformer | 5 (80%) | 28 | 7 | 1.000 | 1.000 | 1.000 (7) | 1.000 (1) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.333 / 0.667 / 0.667 / 0.889 | 0.333 / 0.556 / 0.778 / 0.889 |
| 1-layer Transformer | 6 (100%) (cp_ce_converged) | 30 | 2 | 1.000 | 1.000 | 1.000 (4) | 1.000 (1) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.333 / 0.889 / 0.889 / 1.000 | 0.111 / 0.667 / 1.000 / 1.000 |
| linear probe | 1 (20%) | 2 | 1 | 1.000 | 1.000 | 1.000 (1) | 1.000 (1) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.111 / 0.222 / 0.333 / 0.444 | 0.111 / 0.333 / 0.333 / 0.556 |
| linear probe | 3 (50%) | 16 | 6 | 1.000 | 1.000 | 1.000 (9) | 1.000 (1) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.222 / 0.333 / 0.444 / 0.667 | 0.111 / 0.556 / 0.778 / 1.000 |
| linear probe | 5 (80%) | 28 | 8 | 1.000 | 1.000 | 1.000 (5) | 1.000 (1) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.556 / 0.667 / 0.889 / 0.889 | 0.333 / 0.667 / 0.889 / 0.889 |
| linear probe | 6 (100%) (cp_ce_converged) | 30 | 7 | 1.000 | 1.000 | 1.000 (5) | 1.000 (1) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.667 / 0.667 / 0.889 / 1.000 | 0.444 / 0.667 / 0.889 / 0.889 |

## α = 0.1, target coverage 0.9, qwen3_5_9b

| Scorer | Training problems | Training traces | Best epoch (lowest val. loss) | Test rel. size, best | Test rel. size, last | Test rel. size, highest val. top-1 (epoch) | Test rel. size, best by val. set size (epoch) | Test coverage, best (95% interval) | Test coverage, last (95% interval) | Top-1 / 3 / 5 / 8, best | Top-1 / 3 / 5 / 8, last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 1 (20%) | 2 | 1 | 0.961 | 0.889 | 0.961 (1) | 0.961 (1) | 1.000 (1.000–1.000) | 0.889 (0.000–1.000) | 0.000 / 0.111 / 0.222 / 0.556 | 0.000 / 0.444 / 0.778 / 0.778 |
| per-step MLP | 3 (50%) | 16 | 9 | 0.984 | 0.910 | 0.910 (12) | 0.800 (1) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.000 / 0.667 / 0.889 / 0.889 | 0.111 / 0.333 / 0.667 / 1.000 |
| per-step MLP | 5 (80%) | 28 | 5 | 0.849 | 0.776 | 0.862 (10) | 0.811 (1) | 1.000 (1.000–1.000) | 0.889 (0.667–1.000) | 0.444 / 0.778 / 0.778 / 0.778 | 0.222 / 0.556 / 0.556 / 0.778 |
| per-step MLP | 6 (100%) (cp_ce_converged) | 30 | 4 | 0.636 | 0.922 | 0.600 (5) | 0.794 (1) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.444 / 0.778 / 0.889 / 1.000 | 0.556 / 0.667 / 0.667 / 0.889 |
| 1-layer Transformer | 1 (20%) | 2 | 1 | 0.976 | 0.946 | 0.964 (5) | 0.976 (1) | 1.000 (1.000–1.000) | 0.889 (0.000–1.000) | 0.111 / 0.111 / 0.444 / 0.556 | 0.000 / 0.222 / 0.444 / 0.889 |
| 1-layer Transformer | 3 (50%) | 16 | 4 | 0.990 | 0.984 | 0.974 (5) | 0.947 (1) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.000 / 0.444 / 0.778 / 0.889 | 0.000 / 0.444 / 0.778 / 0.778 |
| 1-layer Transformer | 5 (80%) | 28 | 7 | 0.908 | 0.900 | 0.908 (7) | 0.982 (1) | 1.000 (1.000–1.000) | 0.889 (0.667–1.000) | 0.333 / 0.667 / 0.667 / 0.889 | 0.333 / 0.556 / 0.778 / 0.889 |
| 1-layer Transformer | 6 (100%) (cp_ce_converged) | 30 | 2 | 0.722 | 0.941 | 0.805 (4) | 0.971 (1) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.333 / 0.889 / 0.889 / 1.000 | 0.111 / 0.667 / 1.000 / 1.000 |
| linear probe | 1 (20%) | 2 | 1 | 0.736 | 0.981 | 0.736 (1) | 0.736 (1) | 0.444 (0.000–1.000) | 1.000 (1.000–1.000) | 0.111 / 0.222 / 0.333 / 0.444 | 0.111 / 0.333 / 0.333 / 0.556 |
| linear probe | 3 (50%) | 16 | 6 | 0.948 | 0.979 | 0.970 (9) | 0.811 (1) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.222 / 0.333 / 0.444 / 0.667 | 0.111 / 0.556 / 0.778 / 1.000 |
| linear probe | 5 (80%) | 28 | 8 | 0.847 | 0.892 | 0.781 (5) | 0.797 (1) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.556 / 0.667 / 0.889 / 0.889 | 0.333 / 0.667 / 0.889 / 0.889 |
| linear probe | 6 (100%) (cp_ce_converged) | 30 | 7 | 0.727 | 0.789 | 0.665 (5) | 0.767 (1) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.667 / 0.667 / 0.889 / 1.000 | 0.444 / 0.667 / 0.889 / 0.889 |

## α = 0.2, target coverage 0.8, qwen3_5_9b

| Scorer | Training problems | Training traces | Best epoch (lowest val. loss) | Test rel. size, best | Test rel. size, last | Test rel. size, highest val. top-1 (epoch) | Test rel. size, best by val. set size (epoch) | Test coverage, best (95% interval) | Test coverage, last (95% interval) | Top-1 / 3 / 5 / 8, best | Top-1 / 3 / 5 / 8, last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 1 (20%) | 2 | 1 | 0.789 | 0.784 | 0.789 (1) | 0.754 (10) | 0.778 (0.600–1.000) | 0.778 (0.000–1.000) | 0.000 / 0.111 / 0.222 / 0.556 | 0.000 / 0.444 / 0.778 / 0.778 |
| per-step MLP | 3 (50%) | 16 | 9 | 0.806 | 0.791 | 0.791 (12) | 0.821 (7) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.000 / 0.667 / 0.889 / 0.889 | 0.111 / 0.333 / 0.667 / 1.000 |
| per-step MLP | 5 (80%) | 28 | 5 | 0.735 | 0.532 | 0.426 (10) | 0.768 (4) | 0.889 (0.667–1.000) | 0.778 (0.333–1.000) | 0.444 / 0.778 / 0.778 / 0.778 | 0.222 / 0.556 / 0.556 / 0.778 |
| per-step MLP | 6 (100%) (cp_ce_converged) | 30 | 4 | 0.547 | 0.695 | 0.547 (5) | 0.547 (4) | 1.000 (1.000–1.000) | 0.889 (0.667–1.000) | 0.444 / 0.778 / 0.889 / 1.000 | 0.556 / 0.667 / 0.667 / 0.889 |
| 1-layer Transformer | 1 (20%) | 2 | 1 | 0.797 | 0.726 | 0.825 (5) | 0.825 (5) | 0.556 (0.000–1.000) | 0.778 (0.000–1.000) | 0.111 / 0.111 / 0.444 / 0.556 | 0.000 / 0.222 / 0.444 / 0.889 |
| 1-layer Transformer | 3 (50%) | 16 | 4 | 0.904 | 0.695 | 0.929 (5) | 0.837 (2) | 1.000 (1.000–1.000) | 0.889 (0.667–1.000) | 0.000 / 0.444 / 0.778 / 0.889 | 0.000 / 0.444 / 0.778 / 0.778 |
| 1-layer Transformer | 5 (80%) | 28 | 7 | 0.887 | 0.723 | 0.887 (7) | 0.723 (12) | 1.000 (1.000–1.000) | 0.889 (0.667–1.000) | 0.333 / 0.667 / 0.667 / 0.889 | 0.333 / 0.556 / 0.778 / 0.889 |
| 1-layer Transformer | 6 (100%) (cp_ce_converged) | 30 | 2 | 0.664 | 0.811 | 0.578 (4) | 0.655 (1) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.333 / 0.889 / 0.889 / 1.000 | 0.111 / 0.667 / 1.000 / 1.000 |
| linear probe | 1 (20%) | 2 | 1 | 0.612 | 0.891 | 0.612 (1) | 0.681 (2) | 0.444 (0.000–1.000) | 0.889 (0.000–1.000) | 0.111 / 0.222 / 0.333 / 0.444 | 0.111 / 0.333 / 0.333 / 0.556 |
| linear probe | 3 (50%) | 16 | 6 | 0.758 | 0.640 | 0.639 (9) | 0.758 (6) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.222 / 0.333 / 0.444 / 0.667 | 0.111 / 0.556 / 0.778 / 1.000 |
| linear probe | 5 (80%) | 28 | 8 | 0.458 | 0.461 | 0.550 (5) | 0.458 (8) | 0.889 (0.667–1.000) | 0.889 (0.667–1.000) | 0.556 / 0.667 / 0.889 / 0.889 | 0.333 / 0.667 / 0.889 / 0.889 |
| linear probe | 6 (100%) (cp_ce_converged) | 30 | 7 | 0.315 | 0.475 | 0.363 (5) | 0.475 (12) | 0.778 (0.000–1.000) | 1.000 (1.000–1.000) | 0.667 / 0.667 / 0.889 / 1.000 | 0.444 / 0.667 / 0.889 / 0.889 |

## Convergence of the training classification loss and selected epochs, qwen3_5_9b

Relative change: |mean of the last 10% of epochs − mean of the 10% before| / earlier mean; absolute change: the signed difference; the 1% rule is on the relative change.

| Scorer | Training problems | Training traces | Epochs | Steps per epoch | first N | stays from N | rel. change, last 10% | abs. change, last 10% | converged (1% rule) | Best epoch (lowest val. loss) | Highest val. top-1 epoch | Best epoch by val. set size, α = 0.05 | Best epoch by val. set size, α = 0.1 | Best epoch by val. set size, α = 0.2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 1 | 2 | 12 | 1 | never | never | 20.52% | -0.3289 | **no** | 1 | 1 | 1 | 1 | 10 |
| per-step MLP | 3 | 16 | 12 | 2 | never | never | 36.67% | -0.3374 | **no** | 9 | 12 | 1 | 1 | 7 |
| per-step MLP | 5 | 28 | 12 | 4 | never | never | 23.11% | -0.0291 | **no** | 5 | 10 | 1 | 1 | 4 |
| 1-layer Transformer | 1 | 2 | 12 | 1 | never | never | 13.80% | -0.0053 | **no** | 1 | 5 | 1 | 1 | 5 |
| 1-layer Transformer | 3 | 16 | 12 | 2 | never | never | 24.52% | -0.0292 | **no** | 4 | 5 | 1 | 1 | 2 |
| 1-layer Transformer | 5 | 28 | 12 | 4 | never | never | 15.00% | -0.0081 | **no** | 7 | 7 | 1 | 1 | 12 |
| linear probe | 1 | 2 | 12 | 1 | never | never | 49.06% | +0.0000 | **no** | 1 | 1 | 1 | 1 | 2 |
| linear probe | 3 | 16 | 12 | 2 | never | never | 9.39% | -0.0133 | **no** | 6 | 9 | 1 | 1 | 6 |
| linear probe | 5 | 28 | 12 | 4 | never | never | 16.81% | -0.0364 | **no** | 8 | 5 | 1 | 1 | 8 |

## Figures

- `plots/learning_curve.png`
- `plots/training_curves_logx.png`
- `plots/training_curves_linx.png`
