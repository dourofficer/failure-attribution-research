# cp_learning_curve

Cross-entropy from scratch for 12 epochs on nested subsets of the 10,000 training traces (each subset is the first n traces of one fixed permutation, seed 0; its own standardisation statistics), seed 0, validation, calibration and test splits unchanged. Epochs count from 1.

**Selection.** *Best* is the epoch with the lowest validation cross-entropy (ties: the earliest), one checkpoint per run, the same at every α; its sets are still calibrated at each α. Secondary columns: *highest val. top-1* (ties: the earliest) and *best by val. set size*, the epoch with the lowest calibrated relative set size on validation at the table's α (two fixed halves of the validation split). *Last* is the final epoch. Test: calibrated on the calibration split at the table's α, evaluated on the test split. Top-1 and top-5: share of test traces whose true step is among the 1 or 5 highest-scored steps, at that checkpoint.

A smaller subset gets fewer optimiser steps per epoch (batch 256), so the same 12 epochs are fewer updates; the convergence table gives the steps per epoch.

The 10,000-trace rows are read from `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/results.json` (cp_ce_converged, the same settings on all training traces).

## α = 0.05, target coverage 0.95, qwen3_5_9b

| Scorer | Training traces | Best epoch (lowest val. loss) | Test rel. size, best | Test rel. size, last | Test rel. size, highest val. top-1 (epoch) | Test rel. size, best by val. set size (epoch) | Test coverage, best | Test coverage, last | Top-1, best | Top-1, last | Top-5, best | Top-5, last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 4 | 12 | 1.000 | 1.000 | 1.000 (10) | 1.000 (1) | 1.000 | 1.000 | 0.312 | 0.312 | 0.438 | 0.438 |
| per-step MLP | 8 | 12 | 1.000 | 1.000 | 1.000 (9) | 1.000 (1) | 1.000 | 1.000 | 0.188 | 0.188 | 0.438 | 0.438 |
| per-step MLP | 16 | 12 | 1.000 | 1.000 | 1.000 (7) | 1.000 (1) | 1.000 | 1.000 | 0.375 | 0.375 | 0.688 | 0.688 |
| per-step MLP | 24 | 6 | 1.000 | 1.000 | 1.000 (4) | 1.000 (1) | 1.000 | 1.000 | 0.250 | 0.188 | 0.750 | 0.812 |
| per-step MLP | 32 (cp_ce_converged) | 6 | 1.000 | 1.000 | 1.000 (1) | 1.000 (1) | 1.000 | 1.000 | 0.250 | 0.250 | 0.688 | 0.750 |
| 1-layer Transformer | 4 | 2 | 1.000 | 1.000 | 1.000 (1) | 1.000 (1) | 1.000 | 1.000 | 0.188 | 0.125 | 0.375 | 0.562 |
| 1-layer Transformer | 8 | 1 | 1.000 | 1.000 | 1.000 (1) | 1.000 (1) | 1.000 | 1.000 | 0.188 | 0.125 | 0.312 | 0.625 |
| 1-layer Transformer | 16 | 2 | 1.000 | 1.000 | 1.000 (5) | 1.000 (1) | 1.000 | 1.000 | 0.188 | 0.312 | 0.688 | 0.875 |
| 1-layer Transformer | 24 | 2 | 1.000 | 1.000 | 1.000 (2) | 1.000 (1) | 1.000 | 1.000 | 0.312 | 0.188 | 0.625 | 0.938 |
| 1-layer Transformer | 32 (cp_ce_converged) | 2 | 1.000 | 1.000 | 1.000 (2) | 1.000 (1) | 1.000 | 1.000 | 0.312 | 0.188 | 0.625 | 0.750 |
| linear probe | 4 | 6 | 1.000 | 1.000 | 1.000 (8) | 1.000 (1) | 1.000 | 1.000 | 0.250 | 0.125 | 0.500 | 0.562 |
| linear probe | 8 | 5 | 1.000 | 1.000 | 1.000 (5) | 1.000 (1) | 1.000 | 1.000 | 0.250 | 0.312 | 0.625 | 0.562 |
| linear probe | 16 | 6 | 1.000 | 1.000 | 1.000 (3) | 1.000 (1) | 1.000 | 1.000 | 0.375 | 0.250 | 0.688 | 0.750 |
| linear probe | 24 | 4 | 1.000 | 1.000 | 1.000 (3) | 1.000 (1) | 1.000 | 1.000 | 0.438 | 0.375 | 0.625 | 0.688 |
| linear probe | 32 (cp_ce_converged) | 5 | 1.000 | 1.000 | 1.000 (5) | 1.000 (1) | 1.000 | 1.000 | 0.375 | 0.375 | 0.688 | 0.750 |

## α = 0.1, target coverage 0.9, qwen3_5_9b

| Scorer | Training traces | Best epoch (lowest val. loss) | Test rel. size, best | Test rel. size, last | Test rel. size, highest val. top-1 (epoch) | Test rel. size, best by val. set size (epoch) | Test coverage, best | Test coverage, last | Top-1, best | Top-1, last | Top-5, best | Top-5, last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 4 | 12 | 0.917 | 0.917 | 0.936 (10) | 1.000 (1) | 0.938 | 0.938 | 0.312 | 0.312 | 0.438 | 0.438 |
| per-step MLP | 8 | 12 | 0.938 | 0.938 | 0.954 (9) | 1.000 (1) | 0.938 | 0.938 | 0.188 | 0.188 | 0.438 | 0.438 |
| per-step MLP | 16 | 12 | 0.817 | 0.817 | 0.921 (7) | 1.000 (1) | 0.938 | 0.938 | 0.375 | 0.375 | 0.688 | 0.688 |
| per-step MLP | 24 | 6 | 0.954 | 0.896 | 0.985 (4) | 1.000 (1) | 1.000 | 1.000 | 0.250 | 0.188 | 0.750 | 0.812 |
| per-step MLP | 32 (cp_ce_converged) | 6 | 0.892 | 0.903 | 1.000 (1) | 1.000 (1) | 1.000 | 1.000 | 0.250 | 0.250 | 0.688 | 0.750 |
| 1-layer Transformer | 4 | 2 | 0.897 | 0.924 | 0.953 (1) | 0.953 (1) | 1.000 | 1.000 | 0.188 | 0.125 | 0.375 | 0.562 |
| 1-layer Transformer | 8 | 1 | 0.954 | 0.943 | 0.954 (1) | 0.954 (1) | 1.000 | 1.000 | 0.188 | 0.125 | 0.312 | 0.625 |
| 1-layer Transformer | 16 | 2 | 0.953 | 0.831 | 0.857 (5) | 0.971 (1) | 1.000 | 1.000 | 0.188 | 0.312 | 0.688 | 0.875 |
| 1-layer Transformer | 24 | 2 | 0.871 | 0.920 | 0.871 (2) | 0.949 (1) | 1.000 | 1.000 | 0.312 | 0.188 | 0.625 | 0.938 |
| 1-layer Transformer | 32 (cp_ce_converged) | 2 | 0.879 | 0.797 | 0.879 (2) | 0.909 (1) | 1.000 | 1.000 | 0.312 | 0.188 | 0.625 | 0.750 |
| linear probe | 4 | 6 | 0.890 | 0.911 | 0.904 (8) | 0.857 (1) | 0.875 | 0.875 | 0.250 | 0.125 | 0.500 | 0.562 |
| linear probe | 8 | 5 | 0.955 | 0.959 | 0.955 (5) | 0.885 (1) | 0.875 | 0.938 | 0.250 | 0.312 | 0.625 | 0.562 |
| linear probe | 16 | 6 | 0.933 | 0.889 | 0.959 (3) | 0.771 (1) | 0.938 | 0.938 | 0.375 | 0.250 | 0.688 | 0.750 |
| linear probe | 24 | 4 | 0.847 | 0.661 | 0.851 (3) | 0.774 (1) | 0.938 | 0.938 | 0.438 | 0.375 | 0.625 | 0.688 |
| linear probe | 32 (cp_ce_converged) | 5 | 0.821 | 0.799 | 0.821 (5) | 0.704 (1) | 0.938 | 0.938 | 0.375 | 0.375 | 0.688 | 0.750 |

## α = 0.2, target coverage 0.8, qwen3_5_9b

| Scorer | Training traces | Best epoch (lowest val. loss) | Test rel. size, best | Test rel. size, last | Test rel. size, highest val. top-1 (epoch) | Test rel. size, best by val. set size (epoch) | Test coverage, best | Test coverage, last | Top-1, best | Top-1, last | Top-5, best | Top-5, last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 4 | 12 | 0.853 | 0.853 | 0.888 (10) | 0.994 (1) | 0.938 | 0.938 | 0.312 | 0.312 | 0.438 | 0.438 |
| per-step MLP | 8 | 12 | 0.774 | 0.774 | 0.827 (9) | 0.997 (1) | 0.875 | 0.875 | 0.188 | 0.188 | 0.438 | 0.438 |
| per-step MLP | 16 | 12 | 0.630 | 0.630 | 0.619 (7) | 0.950 (4) | 0.875 | 0.875 | 0.375 | 0.375 | 0.688 | 0.688 |
| per-step MLP | 24 | 6 | 0.668 | 0.554 | 0.643 (4) | 0.979 (1) | 0.875 | 0.875 | 0.250 | 0.188 | 0.750 | 0.812 |
| per-step MLP | 32 (cp_ce_converged) | 6 | 0.778 | 0.537 | 0.973 (1) | 0.762 (4) | 1.000 | 0.875 | 0.250 | 0.250 | 0.688 | 0.750 |
| 1-layer Transformer | 4 | 2 | 0.648 | 0.723 | 0.611 (1) | 0.702 (8) | 0.875 | 0.938 | 0.188 | 0.125 | 0.375 | 0.562 |
| 1-layer Transformer | 8 | 1 | 0.718 | 0.888 | 0.718 (1) | 0.718 (1) | 0.875 | 1.000 | 0.188 | 0.125 | 0.312 | 0.625 |
| 1-layer Transformer | 16 | 2 | 0.500 | 0.572 | 0.459 (5) | 0.500 (2) | 0.875 | 0.938 | 0.188 | 0.312 | 0.688 | 0.875 |
| 1-layer Transformer | 24 | 2 | 0.615 | 0.586 | 0.615 (2) | 0.426 (1) | 0.938 | 1.000 | 0.312 | 0.188 | 0.625 | 0.938 |
| 1-layer Transformer | 32 (cp_ce_converged) | 2 | 0.505 | 0.569 | 0.505 (2) | 0.569 (12) | 0.812 | 0.938 | 0.312 | 0.188 | 0.625 | 0.750 |
| linear probe | 4 | 6 | 0.612 | 0.636 | 0.589 (8) | 0.576 (3) | 0.812 | 0.812 | 0.250 | 0.125 | 0.500 | 0.562 |
| linear probe | 8 | 5 | 0.664 | 0.692 | 0.664 (5) | 0.537 (3) | 0.875 | 0.875 | 0.250 | 0.312 | 0.625 | 0.562 |
| linear probe | 16 | 6 | 0.542 | 0.506 | 0.576 (3) | 0.551 (4) | 0.875 | 0.812 | 0.375 | 0.250 | 0.688 | 0.750 |
| linear probe | 24 | 4 | 0.552 | 0.550 | 0.554 (3) | 0.554 (3) | 0.875 | 0.875 | 0.438 | 0.375 | 0.625 | 0.688 |
| linear probe | 32 (cp_ce_converged) | 5 | 0.400 | 0.390 | 0.400 (5) | 0.434 (4) | 0.750 | 0.750 | 0.375 | 0.375 | 0.688 | 0.750 |

## Convergence of the training classification loss and selected epochs, qwen3_5_9b

Relative change: |mean of the last 10% of epochs − mean of the 10% before| / earlier mean; absolute change: the signed difference; the 1% rule is on the relative change.

| Scorer | Training traces | Epochs | Steps per epoch | first N | stays from N | rel. change, last 10% | abs. change, last 10% | converged (1% rule) | Best epoch (lowest val. loss) | Highest val. top-1 epoch | Best epoch by val. set size, α = 0.05 | Best epoch by val. set size, α = 0.1 | Best epoch by val. set size, α = 0.2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 4 | 12 | 1 | never | never | 31.61% | -0.5763 | **no** | 12 | 10 | 1 | 1 | 1 |
| per-step MLP | 8 | 12 | 1 | never | never | 8.74% | -0.1214 | **no** | 12 | 9 | 1 | 1 | 1 |
| per-step MLP | 16 | 12 | 2 | never | never | 14.26% | -0.1166 | **no** | 12 | 7 | 1 | 1 | 4 |
| per-step MLP | 24 | 12 | 3 | never | never | 30.19% | -0.0632 | **no** | 6 | 4 | 1 | 1 | 1 |
| 1-layer Transformer | 4 | 12 | 1 | never | never | 25.52% | -0.0193 | **no** | 2 | 1 | 1 | 1 | 8 |
| 1-layer Transformer | 8 | 12 | 1 | never | never | 11.04% | -0.0129 | **no** | 1 | 1 | 1 | 1 | 1 |
| 1-layer Transformer | 16 | 12 | 2 | never | never | 38.44% | -0.0362 | **no** | 2 | 5 | 1 | 1 | 2 |
| 1-layer Transformer | 24 | 12 | 3 | never | never | 20.97% | -0.0112 | **no** | 2 | 2 | 1 | 1 | 1 |
| linear probe | 4 | 12 | 1 | never | never | 33.60% | -0.0037 | **no** | 6 | 8 | 1 | 1 | 3 |
| linear probe | 8 | 12 | 1 | never | never | 30.52% | -0.0129 | **no** | 5 | 5 | 1 | 1 | 3 |
| linear probe | 16 | 12 | 2 | never | never | 25.24% | -0.0252 | **no** | 6 | 3 | 1 | 1 | 4 |
| linear probe | 24 | 12 | 3 | never | never | 20.31% | -0.0194 | **no** | 4 | 3 | 1 | 1 | 3 |

## Figures

- `plots/learning_curve.png`
- `plots/training_curves.png`
