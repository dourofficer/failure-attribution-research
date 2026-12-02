# cp_ce_converged

Cross-entropy from scratch for 12/12/12 epochs (in the order of the tables), one run per scorer (seed 0, all 10,000 training traces). Epochs count from 1.

**Selection.** *Best* is the epoch with the lowest validation cross-entropy (mean over validation traces of −log π of the true step, model in evaluation mode; ties: the earliest), one checkpoint per run, the same at every α; its sets are still calibrated at each α. Two secondary rows: *highest validation top-1* (ties: the earliest), and *best by validation set size at α*, the epoch with the lowest calibrated relative set size on validation at that α (two fixed halves of the validation split, calibrate on one, score the other, both ways). *Last* is the final epoch.

Test: calibrated on the calibration split at the table's α, evaluated on the test split. Top-k: share of test traces whose true step is among the k highest-scored steps. The soft sizes are the three set-size losses of the campaign at the calibrated test threshold, to compare with the real test relative size.

Convergence of the mean training classification loss per epoch (src/utils/cp_convergence.py): *rel. change* is |mean of the last 10% of epochs − mean of the 10% before| divided by the earlier mean, *abs. change* the signed difference of the two means; the 1% rule is on the relative change. *First N* is the smallest N (at least 10) at which training for N epochs would have met the rule, *stays from N* the smallest N from which every longer run would also have met it.

## Convergence and selected epochs, qwen3_5_9b

| Scorer | Epochs | first N | stays from N | rel. change, last 10% | abs. change, last 10% | converged (1% rule) | Best epoch (lowest validation loss) | Highest validation top-1 epoch | Best epoch by validation set size, α = 0.05 | Best epoch by validation set size, α = 0.1 | Best epoch by validation set size, α = 0.2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 12 | never | never | 43.29% | -0.0481 | **no** | 6 | 1 | 1 | 1 | 4 |
| 1-layer Transformer | 12 | never | never | 40.28% | -0.0148 | **no** | 2 | 2 | 1 | 1 | 12 |
| linear probe | 12 | never | never | 17.46% | -0.0258 | **no** | 5 | 5 | 1 | 1 | 4 |

## α = 0.05, target coverage 0.95, qwen3_5_9b

| Scorer | Checkpoint | Epoch | Val top-1 | Val rel. size | Val coverage | Test rel. size | Test coverage | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-prob. τ 0.5 | Soft size, prob. τ 0.1 | Soft size, prob. τ 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | best (lowest validation loss) | 6 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.250 | 0.688 | 0.688 | 0.812 | 1.000 | 1.000 | 1.000 |
| per-step MLP | highest validation top-1 | 1 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.312 | 0.562 | 0.625 | 0.812 | 1.000 | 1.000 | 1.000 |
| per-step MLP | best by validation set size at α | 1 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.312 | 0.562 | 0.625 | 0.812 | 1.000 | 1.000 | 1.000 |
| per-step MLP | last | 12 | 0.125 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.250 | 0.562 | 0.750 | 0.938 | 1.000 | 1.000 | 1.000 |
| 1-layer Transformer | best (lowest validation loss) | 2 | 0.375 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.312 | 0.562 | 0.625 | 0.812 | 1.000 | 1.000 | 1.000 |
| 1-layer Transformer | highest validation top-1 | 2 | 0.375 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.312 | 0.562 | 0.625 | 0.812 | 1.000 | 1.000 | 1.000 |
| 1-layer Transformer | best by validation set size at α | 1 | 0.312 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.250 | 0.500 | 0.750 | 0.812 | 1.000 | 1.000 | 1.000 |
| 1-layer Transformer | last | 12 | 0.125 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.188 | 0.625 | 0.750 | 0.938 | 1.000 | 1.000 | 1.000 |
| linear probe | best (lowest validation loss) | 5 | 0.312 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.375 | 0.625 | 0.688 | 0.812 | 1.000 | 1.000 | 1.000 |
| linear probe | highest validation top-1 | 5 | 0.312 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.375 | 0.625 | 0.688 | 0.812 | 1.000 | 1.000 | 1.000 |
| linear probe | best by validation set size at α | 1 | 0.062 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.188 | 0.375 | 0.438 | 0.562 | 1.000 | 1.000 | 1.000 |
| linear probe | last | 12 | 0.125 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.375 | 0.688 | 0.750 | 0.812 | 1.000 | 1.000 | 1.000 |

## α = 0.1, target coverage 0.9, qwen3_5_9b

| Scorer | Checkpoint | Epoch | Val top-1 | Val rel. size | Val coverage | Test rel. size | Test coverage | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-prob. τ 0.5 | Soft size, prob. τ 0.1 | Soft size, prob. τ 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | best (lowest validation loss) | 6 | 0.250 | 1.000 | 1.000 | 0.892 | 1.000 | 15.31 | 0.250 | 0.688 | 0.688 | 0.812 | 0.825 | 0.602 | 0.511 |
| per-step MLP | highest validation top-1 | 1 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.312 | 0.562 | 0.625 | 0.812 | 0.900 | 0.597 | 0.510 |
| per-step MLP | best by validation set size at α | 1 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.312 | 0.562 | 0.625 | 0.812 | 0.900 | 0.597 | 0.510 |
| per-step MLP | last | 12 | 0.125 | 1.000 | 1.000 | 0.903 | 1.000 | 15.50 | 0.250 | 0.562 | 0.750 | 0.938 | 0.902 | 0.580 | 0.514 |
| 1-layer Transformer | best (lowest validation loss) | 2 | 0.375 | 1.000 | 1.000 | 0.879 | 1.000 | 15.12 | 0.312 | 0.562 | 0.625 | 0.812 | 0.861 | 0.610 | 0.514 |
| 1-layer Transformer | highest validation top-1 | 2 | 0.375 | 1.000 | 1.000 | 0.879 | 1.000 | 15.12 | 0.312 | 0.562 | 0.625 | 0.812 | 0.861 | 0.610 | 0.514 |
| 1-layer Transformer | best by validation set size at α | 1 | 0.312 | 1.000 | 1.000 | 0.909 | 1.000 | 15.62 | 0.250 | 0.500 | 0.750 | 0.812 | 0.868 | 0.613 | 0.513 |
| 1-layer Transformer | last | 12 | 0.125 | 1.000 | 1.000 | 0.797 | 1.000 | 13.69 | 0.188 | 0.625 | 0.750 | 0.938 | 0.789 | 0.577 | 0.514 |
| linear probe | best (lowest validation loss) | 5 | 0.312 | 1.000 | 1.000 | 0.821 | 0.938 | 14.19 | 0.375 | 0.625 | 0.688 | 0.812 | 0.812 | 0.604 | 0.514 |
| linear probe | highest validation top-1 | 5 | 0.312 | 1.000 | 1.000 | 0.821 | 0.938 | 14.19 | 0.375 | 0.625 | 0.688 | 0.812 | 0.812 | 0.604 | 0.514 |
| linear probe | best by validation set size at α | 1 | 0.062 | 1.000 | 1.000 | 0.704 | 0.750 | 12.06 | 0.188 | 0.375 | 0.438 | 0.562 | 0.615 | 0.551 | 0.505 |
| linear probe | last | 12 | 0.125 | 1.000 | 1.000 | 0.799 | 0.938 | 13.81 | 0.375 | 0.688 | 0.750 | 0.812 | 0.791 | 0.592 | 0.514 |

## α = 0.2, target coverage 0.8, qwen3_5_9b

| Scorer | Checkpoint | Epoch | Val top-1 | Val rel. size | Val coverage | Test rel. size | Test coverage | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-prob. τ 0.5 | Soft size, prob. τ 0.1 | Soft size, prob. τ 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | best (lowest validation loss) | 6 | 0.250 | 0.706 | 0.875 | 0.778 | 1.000 | 13.38 | 0.250 | 0.688 | 0.688 | 0.812 | 0.679 | 0.579 | 0.509 |
| per-step MLP | highest validation top-1 | 1 | 0.250 | 0.741 | 0.812 | 0.973 | 1.000 | 16.62 | 0.312 | 0.562 | 0.625 | 0.812 | 0.611 | 0.530 | 0.503 |
| per-step MLP | best by validation set size at α | 4 | 0.125 | 0.542 | 0.875 | 0.762 | 1.000 | 13.00 | 0.250 | 0.562 | 0.625 | 0.875 | 0.633 | 0.548 | 0.505 |
| per-step MLP | last | 12 | 0.125 | 0.913 | 0.938 | 0.537 | 0.875 | 9.31 | 0.250 | 0.562 | 0.750 | 0.938 | 0.547 | 0.574 | 0.514 |
| 1-layer Transformer | best (lowest validation loss) | 2 | 0.375 | 0.522 | 0.938 | 0.505 | 0.812 | 8.75 | 0.312 | 0.562 | 0.625 | 0.812 | 0.492 | 0.571 | 0.510 |
| 1-layer Transformer | highest validation top-1 | 2 | 0.375 | 0.522 | 0.938 | 0.505 | 0.812 | 8.75 | 0.312 | 0.562 | 0.625 | 0.812 | 0.492 | 0.571 | 0.510 |
| 1-layer Transformer | best by validation set size at α | 12 | 0.125 | 0.467 | 0.750 | 0.569 | 0.938 | 9.88 | 0.188 | 0.625 | 0.750 | 0.938 | 0.585 | 0.573 | 0.514 |
| 1-layer Transformer | last | 12 | 0.125 | 0.467 | 0.750 | 0.569 | 0.938 | 9.88 | 0.188 | 0.625 | 0.750 | 0.938 | 0.585 | 0.573 | 0.514 |
| linear probe | best (lowest validation loss) | 5 | 0.312 | 0.531 | 0.875 | 0.400 | 0.750 | 6.94 | 0.375 | 0.625 | 0.688 | 0.812 | 0.386 | 0.531 | 0.506 |
| linear probe | highest validation top-1 | 5 | 0.312 | 0.531 | 0.875 | 0.400 | 0.750 | 6.94 | 0.375 | 0.625 | 0.688 | 0.812 | 0.386 | 0.531 | 0.506 |
| linear probe | best by validation set size at α | 4 | 0.250 | 0.503 | 0.812 | 0.434 | 0.750 | 7.50 | 0.375 | 0.625 | 0.625 | 0.812 | 0.414 | 0.536 | 0.506 |
| linear probe | last | 12 | 0.125 | 0.626 | 0.938 | 0.390 | 0.750 | 6.75 | 0.375 | 0.688 | 0.750 | 0.812 | 0.398 | 0.554 | 0.510 |

## Checkpoints, qwen3_5_9b

- per-step MLP: last `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/ce_mlp/sweep/qwen3_5_9b.last.pt`; best (lowest validation loss) `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/ce_mlp/sweep/qwen3_5_9b.best_val_loss.pt`; highest validation top-1 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/ce_mlp/sweep/qwen3_5_9b.best_top1.pt`; best by validation set size at α = 0.05 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/ce_mlp/sweep/qwen3_5_9b.best_a0.05.pt`; best by validation set size at α = 0.1 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/ce_mlp/sweep/qwen3_5_9b.best_a0.1.pt`; best by validation set size at α = 0.2 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/ce_mlp/sweep/qwen3_5_9b.best_a0.2.pt`
- 1-layer Transformer: last `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/ce_transformer/sweep/qwen3_5_9b.last.pt`; best (lowest validation loss) `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/ce_transformer/sweep/qwen3_5_9b.best_val_loss.pt`; highest validation top-1 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/ce_transformer/sweep/qwen3_5_9b.best_top1.pt`; best by validation set size at α = 0.05 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/ce_transformer/sweep/qwen3_5_9b.best_a0.05.pt`; best by validation set size at α = 0.1 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/ce_transformer/sweep/qwen3_5_9b.best_a0.1.pt`; best by validation set size at α = 0.2 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/ce_transformer/sweep/qwen3_5_9b.best_a0.2.pt`
- linear probe: last `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/ce_linear/sweep/qwen3_5_9b.last.pt`; best (lowest validation loss) `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/ce_linear/sweep/qwen3_5_9b.best_val_loss.pt`; highest validation top-1 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/ce_linear/sweep/qwen3_5_9b.best_top1.pt`; best by validation set size at α = 0.05 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/ce_linear/sweep/qwen3_5_9b.best_a0.05.pt`; best by validation set size at α = 0.1 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/ce_linear/sweep/qwen3_5_9b.best_a0.1.pt`; best by validation set size at α = 0.2 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/ce_linear/sweep/qwen3_5_9b.best_a0.2.pt`

## Figures

- `plots/training_curves.png`
- `plots/step_losses.png`
- `plots/best_vs_last.png`
