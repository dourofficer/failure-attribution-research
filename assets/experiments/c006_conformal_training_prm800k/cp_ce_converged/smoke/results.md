# cp_ce_converged

Cross-entropy from scratch for 12/12/12 epochs (in the order of the tables), one run per scorer (seed 0, all 30 training traces of 6 problems). Epochs count from 1.

**Selection.** *Best* is the epoch with the lowest validation cross-entropy (mean over validation traces of −log π of the true step, model in evaluation mode; ties: the earliest), one checkpoint per run, the same at every α; its sets are still calibrated at each α. Two secondary rows: *highest validation top-1* (ties: the earliest), and *best by validation set size at α*, the epoch with the lowest calibrated relative set size on validation at that α (two fixed halves of the validation split, calibrate on one, score the other, both ways). *Last* is the final epoch.

Test: calibrated on the calibration split at the table's α, evaluated on the test split. Top-k: share of test traces whose true step is among the k highest-scored steps. The soft sizes are the three set-size losses of the campaign at the calibrated test threshold, to compare with the real test relative size.

*Coverage 95% interval*: percentile interval of test coverage over 1,000 bootstrap resamples of the test problems (seed 0; each resample draws as many problems as the test split has, with replacement, and keeps all their traces); the threshold calibrated on the calibration split is held fixed, so the interval is the spread due to the test problems only.

Convergence of the mean training classification loss per epoch (src/utils/cp_convergence.py): *rel. change* is |mean of the last 10% of epochs − mean of the 10% before| divided by the earlier mean, *abs. change* the signed difference of the two means; the 1% rule is on the relative change. *First N* is the smallest N (at least 10) at which training for N epochs would have met the rule, *stays from N* the smallest N from which every longer run would also have met it.

## Recipe, qwen3_5_9b

| Scorer | Peak learning rate | Schedule | Weight decay | Input dropout | Epochs |
| --- | --- | --- | --- | --- | --- |
| per-step MLP | 0.001 | constant | 0.5 | 0.3 | 12 |
| 1-layer Transformer | 0.001 | constant | 0.5 | 0.3 | 12 |
| linear probe | 0.001 | constant | 0.5 | 0.3 | 12 |

## Convergence and selected epochs, qwen3_5_9b

| Scorer | Epochs | first N | stays from N | rel. change, last 10% | abs. change, last 10% | converged (1% rule) | Best epoch (lowest validation loss) | Highest validation top-1 epoch | Best epoch by validation set size, α = 0.05 | Best epoch by validation set size, α = 0.1 | Best epoch by validation set size, α = 0.2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 12 | never | never | 82.07% | -0.0803 | **no** | 4 | 5 | 1 | 1 | 4 |
| 1-layer Transformer | 12 | never | never | 47.68% | -0.0252 | **no** | 2 | 4 | 1 | 1 | 1 |
| linear probe | 12 | never | never | 21.51% | +0.0385 | **no** | 7 | 5 | 1 | 1 | 12 |

## α = 0.05, target coverage 0.95, qwen3_5_9b

| Scorer | Checkpoint | Epoch | Val top-1 | Val rel. size | Val coverage | Test rel. size | Test coverage | Test coverage 95% interval (problems) | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-prob. τ 0.5 | Soft size, prob. τ 0.1 | Soft size, prob. τ 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | best (lowest validation loss) | 4 | 0.134 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000–1.000 | 14.33 | 0.444 | 0.778 | 0.889 | 1.000 | 1.000 | 1.000 | 1.000 |
| per-step MLP | highest validation top-1 | 5 | 0.196 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000–1.000 | 14.33 | 0.556 | 0.667 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| per-step MLP | best by validation set size at α | 1 | 0.071 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000–1.000 | 14.33 | 0.222 | 0.444 | 0.778 | 0.889 | 1.000 | 1.000 | 1.000 |
| per-step MLP | last | 12 | 0.125 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000–1.000 | 14.33 | 0.556 | 0.667 | 0.667 | 0.889 | 1.000 | 1.000 | 1.000 |
| 1-layer Transformer | best (lowest validation loss) | 2 | 0.134 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000–1.000 | 14.33 | 0.333 | 0.889 | 0.889 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1-layer Transformer | highest validation top-1 | 4 | 0.196 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000–1.000 | 14.33 | 0.444 | 0.778 | 0.889 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1-layer Transformer | best by validation set size at α | 1 | 0.143 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000–1.000 | 14.33 | 0.111 | 0.444 | 0.556 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1-layer Transformer | last | 12 | 0.196 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000–1.000 | 14.33 | 0.111 | 0.667 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| linear probe | best (lowest validation loss) | 7 | 0.196 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000–1.000 | 14.33 | 0.667 | 0.667 | 0.889 | 1.000 | 1.000 | 1.000 | 1.000 |
| linear probe | highest validation top-1 | 5 | 0.196 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000–1.000 | 14.33 | 0.556 | 0.667 | 0.778 | 1.000 | 1.000 | 1.000 | 1.000 |
| linear probe | best by validation set size at α | 1 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000–1.000 | 14.33 | 0.333 | 0.333 | 0.444 | 0.444 | 1.000 | 1.000 | 1.000 |
| linear probe | last | 12 | 0.196 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000–1.000 | 14.33 | 0.444 | 0.667 | 0.889 | 0.889 | 1.000 | 1.000 | 1.000 |

## α = 0.1, target coverage 0.9, qwen3_5_9b

| Scorer | Checkpoint | Epoch | Val top-1 | Val rel. size | Val coverage | Test rel. size | Test coverage | Test coverage 95% interval (problems) | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-prob. τ 0.5 | Soft size, prob. τ 0.1 | Soft size, prob. τ 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | best (lowest validation loss) | 4 | 0.134 | 1.000 | 1.000 | 0.636 | 1.000 | 1.000–1.000 | 8.56 | 0.444 | 0.778 | 0.889 | 1.000 | 0.596 | 0.555 | 0.506 |
| per-step MLP | highest validation top-1 | 5 | 0.196 | 1.000 | 1.000 | 0.600 | 1.000 | 1.000–1.000 | 8.11 | 0.556 | 0.667 | 1.000 | 1.000 | 0.588 | 0.565 | 0.507 |
| per-step MLP | best by validation set size at α | 1 | 0.071 | 1.000 | 1.000 | 0.794 | 0.889 | 0.800–1.000 | 10.22 | 0.222 | 0.444 | 0.778 | 0.889 | 0.624 | 0.546 | 0.505 |
| per-step MLP | last | 12 | 0.125 | 1.000 | 1.000 | 0.922 | 1.000 | 1.000–1.000 | 13.11 | 0.556 | 0.667 | 0.667 | 0.889 | 0.919 | 0.583 | 0.518 |
| 1-layer Transformer | best (lowest validation loss) | 2 | 0.134 | 1.000 | 1.000 | 0.722 | 1.000 | 1.000–1.000 | 10.33 | 0.333 | 0.889 | 0.889 | 1.000 | 0.721 | 0.618 | 0.514 |
| 1-layer Transformer | highest validation top-1 | 4 | 0.196 | 1.000 | 1.000 | 0.805 | 1.000 | 1.000–1.000 | 11.33 | 0.444 | 0.778 | 0.889 | 1.000 | 0.775 | 0.626 | 0.516 |
| 1-layer Transformer | best by validation set size at α | 1 | 0.143 | 1.000 | 1.000 | 0.971 | 1.000 | 1.000–1.000 | 13.89 | 0.111 | 0.444 | 0.556 | 1.000 | 0.860 | 0.629 | 0.515 |
| 1-layer Transformer | last | 12 | 0.196 | 1.000 | 1.000 | 0.941 | 1.000 | 1.000–1.000 | 13.44 | 0.111 | 0.667 | 1.000 | 1.000 | 0.934 | 0.629 | 0.518 |
| linear probe | best (lowest validation loss) | 7 | 0.196 | 1.000 | 1.000 | 0.727 | 1.000 | 1.000–1.000 | 10.11 | 0.667 | 0.667 | 0.889 | 1.000 | 0.711 | 0.613 | 0.515 |
| linear probe | highest validation top-1 | 5 | 0.196 | 1.000 | 1.000 | 0.665 | 1.000 | 1.000–1.000 | 9.22 | 0.556 | 0.667 | 0.778 | 1.000 | 0.657 | 0.601 | 0.512 |
| linear probe | best by validation set size at α | 1 | 0.000 | 1.000 | 1.000 | 0.767 | 0.444 | 0.000–1.000 | 10.44 | 0.333 | 0.333 | 0.444 | 0.444 | 0.662 | 0.574 | 0.508 |
| linear probe | last | 12 | 0.196 | 1.000 | 1.000 | 0.789 | 1.000 | 1.000–1.000 | 11.00 | 0.444 | 0.667 | 0.889 | 0.889 | 0.770 | 0.616 | 0.517 |

## α = 0.2, target coverage 0.8, qwen3_5_9b

| Scorer | Checkpoint | Epoch | Val top-1 | Val rel. size | Val coverage | Test rel. size | Test coverage | Test coverage 95% interval (problems) | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-prob. τ 0.5 | Soft size, prob. τ 0.1 | Soft size, prob. τ 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | best (lowest validation loss) | 4 | 0.134 | 0.622 | 0.857 | 0.547 | 1.000 | 1.000–1.000 | 7.33 | 0.444 | 0.778 | 0.889 | 1.000 | 0.527 | 0.532 | 0.504 |
| per-step MLP | highest validation top-1 | 5 | 0.196 | 0.695 | 0.857 | 0.547 | 1.000 | 1.000–1.000 | 7.33 | 0.556 | 0.667 | 1.000 | 1.000 | 0.522 | 0.543 | 0.505 |
| per-step MLP | best by validation set size at α | 4 | 0.134 | 0.622 | 0.857 | 0.547 | 1.000 | 1.000–1.000 | 7.33 | 0.444 | 0.778 | 0.889 | 1.000 | 0.527 | 0.532 | 0.504 |
| per-step MLP | last | 12 | 0.125 | 0.923 | 0.929 | 0.695 | 0.889 | 0.667–1.000 | 9.44 | 0.556 | 0.667 | 0.667 | 0.889 | 0.676 | 0.581 | 0.518 |
| 1-layer Transformer | best (lowest validation loss) | 2 | 0.134 | 0.729 | 0.857 | 0.664 | 1.000 | 1.000–1.000 | 9.33 | 0.333 | 0.889 | 0.889 | 1.000 | 0.632 | 0.599 | 0.512 |
| 1-layer Transformer | highest validation top-1 | 4 | 0.196 | 0.773 | 0.929 | 0.578 | 1.000 | 1.000–1.000 | 8.00 | 0.444 | 0.778 | 0.889 | 1.000 | 0.588 | 0.593 | 0.512 |
| 1-layer Transformer | best by validation set size at α | 1 | 0.143 | 0.678 | 0.857 | 0.655 | 1.000 | 1.000–1.000 | 9.33 | 0.111 | 0.444 | 0.556 | 1.000 | 0.640 | 0.585 | 0.510 |
| 1-layer Transformer | last | 12 | 0.196 | 0.682 | 0.929 | 0.811 | 1.000 | 1.000–1.000 | 11.44 | 0.111 | 0.667 | 1.000 | 1.000 | 0.802 | 0.623 | 0.517 |
| linear probe | best (lowest validation loss) | 7 | 0.196 | 0.649 | 0.929 | 0.315 | 0.778 | 0.000–1.000 | 4.22 | 0.667 | 0.667 | 0.889 | 1.000 | 0.351 | 0.497 | 0.502 |
| linear probe | highest validation top-1 | 5 | 0.196 | 0.663 | 0.786 | 0.363 | 0.778 | 0.667–1.000 | 4.89 | 0.556 | 0.667 | 0.778 | 1.000 | 0.386 | 0.506 | 0.502 |
| linear probe | best by validation set size at α | 12 | 0.196 | 0.641 | 0.929 | 0.475 | 1.000 | 1.000–1.000 | 6.22 | 0.444 | 0.667 | 0.889 | 0.889 | 0.441 | 0.554 | 0.510 |
| linear probe | last | 12 | 0.196 | 0.641 | 0.929 | 0.475 | 1.000 | 1.000–1.000 | 6.22 | 0.444 | 0.667 | 0.889 | 0.889 | 0.441 | 0.554 | 0.510 |

## Checkpoints, qwen3_5_9b

- per-step MLP: last `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/smoke/ce_mlp/sweep/qwen3_5_9b.last.pt`; best (lowest validation loss) `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/smoke/ce_mlp/sweep/qwen3_5_9b.best_val_loss.pt`; highest validation top-1 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/smoke/ce_mlp/sweep/qwen3_5_9b.best_top1.pt`; best by validation set size at α = 0.05 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/smoke/ce_mlp/sweep/qwen3_5_9b.best_a0.05.pt`; best by validation set size at α = 0.1 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/smoke/ce_mlp/sweep/qwen3_5_9b.best_a0.1.pt`; best by validation set size at α = 0.2 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/smoke/ce_mlp/sweep/qwen3_5_9b.best_a0.2.pt`
- 1-layer Transformer: last `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/smoke/ce_transformer/sweep/qwen3_5_9b.last.pt`; best (lowest validation loss) `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/smoke/ce_transformer/sweep/qwen3_5_9b.best_val_loss.pt`; highest validation top-1 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/smoke/ce_transformer/sweep/qwen3_5_9b.best_top1.pt`; best by validation set size at α = 0.05 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/smoke/ce_transformer/sweep/qwen3_5_9b.best_a0.05.pt`; best by validation set size at α = 0.1 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/smoke/ce_transformer/sweep/qwen3_5_9b.best_a0.1.pt`; best by validation set size at α = 0.2 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/smoke/ce_transformer/sweep/qwen3_5_9b.best_a0.2.pt`
- linear probe: last `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/smoke/ce_linear/sweep/qwen3_5_9b.last.pt`; best (lowest validation loss) `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/smoke/ce_linear/sweep/qwen3_5_9b.best_val_loss.pt`; highest validation top-1 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/smoke/ce_linear/sweep/qwen3_5_9b.best_top1.pt`; best by validation set size at α = 0.05 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/smoke/ce_linear/sweep/qwen3_5_9b.best_a0.05.pt`; best by validation set size at α = 0.1 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/smoke/ce_linear/sweep/qwen3_5_9b.best_a0.1.pt`; best by validation set size at α = 0.2 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/smoke/ce_linear/sweep/qwen3_5_9b.best_a0.2.pt`

## Figures

- `plots/training_curves_logx.png`
- `plots/training_curves_linx.png`
- `plots/step_losses.png`
- `plots/best_vs_last.png`
