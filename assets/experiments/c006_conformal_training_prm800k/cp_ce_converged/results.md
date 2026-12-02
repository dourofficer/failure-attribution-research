# cp_ce_converged

Cross-entropy from scratch for 500/500/500 epochs (in the order of the tables), one run per scorer (seed 0, all 26,152 training traces of 5,042 problems). Epochs count from 1.

**Selection.** *Best* is the epoch with the lowest validation cross-entropy (mean over validation traces of −log π of the true step, model in evaluation mode; ties: the earliest), one checkpoint per run, the same at every α; its sets are still calibrated at each α. Two secondary rows: *highest validation top-1* (ties: the earliest), and *best by validation set size at α*, the epoch with the lowest calibrated relative set size on validation at that α (two fixed halves of the validation split, calibrate on one, score the other, both ways). *Last* is the final epoch.

Test: calibrated on the calibration split at the table's α, evaluated on the test split. Top-k: share of test traces whose true step is among the k highest-scored steps. The soft sizes are the three set-size losses of the campaign at the calibrated test threshold, to compare with the real test relative size.

*Coverage 95% interval*: percentile interval of test coverage over 1,000 bootstrap resamples of the test problems (seed 0; each resample draws as many problems as the test split has, with replacement, and keeps all their traces); the threshold calibrated on the calibration split is held fixed, so the interval is the spread due to the test problems only.

Convergence of the mean training classification loss per epoch (src/utils/cp_convergence.py): *rel. change* is |mean of the last 10% of epochs − mean of the 10% before| divided by the earlier mean, *abs. change* the signed difference of the two means; the 1% rule is on the relative change. *First N* is the smallest N (at least 10) at which training for N epochs would have met the rule, *stays from N* the smallest N from which every longer run would also have met it.

## Recipe, qwen3_5_9b

| Scorer | Peak learning rate | Schedule | Weight decay | Input dropout | Epochs |
| --- | --- | --- | --- | --- | --- |
| per-step MLP | 0.0001 | step (×0.1 after epochs 250, 375) | 0.1 | 0.3 | 500 |
| 1-layer Transformer | 0.0001 | step (×0.1 after epochs 250, 375) | 0.1 | 0.3 | 500 |
| linear probe | 0.0001 | step (×0.1 after epochs 250, 375) | 0.1 | 0.3 | 500 |

## Convergence and selected epochs, qwen3_5_9b

| Scorer | Epochs | first N | stays from N | rel. change, last 10% | abs. change, last 10% | converged (1% rule) | Best epoch (lowest validation loss) | Highest validation top-1 epoch | Best epoch by validation set size, α = 0.05 | Best epoch by validation set size, α = 0.1 | Best epoch by validation set size, α = 0.2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 500 | 10 | 426 | 0.48% | -0.0041 | yes | 14 | 14 | 28 | 30 | 24 |
| 1-layer Transformer | 500 | 10 | 430 | 0.24% | -0.0016 | yes | 17 | 22 | 13 | 14 | 27 |
| linear probe | 500 | 10 | 10 | 0.02% | -0.0004 | yes | 88 | 202 | 105 | 55 | 250 |

## α = 0.05, target coverage 0.95, qwen3_5_9b

| Scorer | Checkpoint | Epoch | Val top-1 | Val rel. size | Val coverage | Test rel. size | Test coverage | Test coverage 95% interval (problems) | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-prob. τ 0.5 | Soft size, prob. τ 0.1 | Soft size, prob. τ 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | best (lowest validation loss) | 14 | 0.422 | 0.537 | 0.949 | 0.537 | 0.948 | 0.942–0.954 | 8.50 | 0.439 | 0.715 | 0.842 | 0.926 | 0.534 | 0.578 | 0.513 |
| per-step MLP | highest validation top-1 | 14 | 0.422 | 0.537 | 0.949 | 0.537 | 0.948 | 0.942–0.954 | 8.50 | 0.439 | 0.715 | 0.842 | 0.926 | 0.534 | 0.578 | 0.513 |
| per-step MLP | best by validation set size at α | 28 | 0.419 | 0.534 | 0.949 | 0.539 | 0.951 | 0.945–0.956 | 8.56 | 0.439 | 0.719 | 0.843 | 0.924 | 0.537 | 0.579 | 0.513 |
| per-step MLP | last | 500 | 0.374 | 0.647 | 0.948 | 0.633 | 0.951 | 0.945–0.957 | 10.23 | 0.375 | 0.665 | 0.800 | 0.905 | 0.629 | 0.572 | 0.516 |
| 1-layer Transformer | best (lowest validation loss) | 17 | 0.419 | 0.534 | 0.950 | 0.523 | 0.950 | 0.944–0.956 | 8.24 | 0.439 | 0.721 | 0.846 | 0.928 | 0.526 | 0.577 | 0.513 |
| 1-layer Transformer | highest validation top-1 | 22 | 0.427 | 0.536 | 0.951 | 0.528 | 0.952 | 0.946–0.957 | 8.34 | 0.438 | 0.723 | 0.850 | 0.930 | 0.532 | 0.578 | 0.514 |
| 1-layer Transformer | best by validation set size at α | 13 | 0.420 | 0.530 | 0.951 | 0.521 | 0.948 | 0.942–0.953 | 8.23 | 0.435 | 0.719 | 0.848 | 0.929 | 0.526 | 0.578 | 0.513 |
| 1-layer Transformer | last | 500 | 0.380 | 0.608 | 0.949 | 0.597 | 0.948 | 0.941–0.954 | 9.62 | 0.397 | 0.669 | 0.802 | 0.902 | 0.596 | 0.569 | 0.516 |
| linear probe | best (lowest validation loss) | 88 | 0.396 | 0.588 | 0.949 | 0.557 | 0.949 | 0.943–0.955 | 8.71 | 0.419 | 0.704 | 0.829 | 0.926 | 0.548 | 0.575 | 0.512 |
| linear probe | highest validation top-1 | 202 | 0.398 | 0.585 | 0.948 | 0.560 | 0.950 | 0.943–0.956 | 8.76 | 0.420 | 0.708 | 0.829 | 0.923 | 0.551 | 0.576 | 0.512 |
| linear probe | best by validation set size at α | 105 | 0.394 | 0.577 | 0.948 | 0.561 | 0.951 | 0.946–0.957 | 8.77 | 0.419 | 0.702 | 0.830 | 0.923 | 0.552 | 0.576 | 0.512 |
| linear probe | last | 500 | 0.394 | 0.586 | 0.948 | 0.558 | 0.949 | 0.943–0.955 | 8.72 | 0.417 | 0.706 | 0.830 | 0.924 | 0.549 | 0.575 | 0.512 |

## α = 0.1, target coverage 0.9, qwen3_5_9b

| Scorer | Checkpoint | Epoch | Val top-1 | Val rel. size | Val coverage | Test rel. size | Test coverage | Test coverage 95% interval (problems) | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-prob. τ 0.5 | Soft size, prob. τ 0.1 | Soft size, prob. τ 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | best (lowest validation loss) | 14 | 0.422 | 0.400 | 0.898 | 0.394 | 0.900 | 0.892–0.909 | 6.13 | 0.439 | 0.715 | 0.842 | 0.926 | 0.405 | 0.547 | 0.509 |
| per-step MLP | highest validation top-1 | 14 | 0.422 | 0.400 | 0.898 | 0.394 | 0.900 | 0.892–0.909 | 6.13 | 0.439 | 0.715 | 0.842 | 0.926 | 0.405 | 0.547 | 0.509 |
| per-step MLP | best by validation set size at α | 30 | 0.420 | 0.391 | 0.899 | 0.393 | 0.899 | 0.890–0.907 | 6.13 | 0.437 | 0.719 | 0.846 | 0.925 | 0.400 | 0.550 | 0.510 |
| per-step MLP | last | 500 | 0.374 | 0.482 | 0.900 | 0.482 | 0.905 | 0.897–0.914 | 7.70 | 0.375 | 0.665 | 0.800 | 0.905 | 0.484 | 0.569 | 0.516 |
| 1-layer Transformer | best (lowest validation loss) | 17 | 0.419 | 0.400 | 0.900 | 0.381 | 0.898 | 0.889–0.907 | 5.92 | 0.439 | 0.721 | 0.846 | 0.928 | 0.395 | 0.548 | 0.510 |
| 1-layer Transformer | highest validation top-1 | 22 | 0.427 | 0.402 | 0.900 | 0.377 | 0.899 | 0.890–0.908 | 5.85 | 0.438 | 0.723 | 0.850 | 0.930 | 0.390 | 0.549 | 0.510 |
| 1-layer Transformer | best by validation set size at α | 14 | 0.422 | 0.395 | 0.897 | 0.392 | 0.900 | 0.891–0.908 | 6.10 | 0.437 | 0.722 | 0.847 | 0.930 | 0.405 | 0.551 | 0.510 |
| 1-layer Transformer | last | 500 | 0.380 | 0.454 | 0.900 | 0.451 | 0.896 | 0.887–0.905 | 7.17 | 0.397 | 0.669 | 0.802 | 0.902 | 0.453 | 0.568 | 0.516 |
| linear probe | best (lowest validation loss) | 88 | 0.396 | 0.434 | 0.900 | 0.429 | 0.907 | 0.899–0.916 | 6.58 | 0.419 | 0.704 | 0.829 | 0.926 | 0.437 | 0.547 | 0.508 |
| linear probe | highest validation top-1 | 202 | 0.398 | 0.442 | 0.902 | 0.428 | 0.907 | 0.899–0.915 | 6.58 | 0.420 | 0.708 | 0.829 | 0.923 | 0.436 | 0.547 | 0.509 |
| linear probe | best by validation set size at α | 55 | 0.394 | 0.433 | 0.899 | 0.425 | 0.904 | 0.896–0.913 | 6.52 | 0.418 | 0.702 | 0.831 | 0.926 | 0.433 | 0.545 | 0.508 |
| linear probe | last | 500 | 0.394 | 0.438 | 0.902 | 0.429 | 0.906 | 0.897–0.914 | 6.59 | 0.417 | 0.706 | 0.830 | 0.924 | 0.437 | 0.547 | 0.508 |

## α = 0.2, target coverage 0.8, qwen3_5_9b

| Scorer | Checkpoint | Epoch | Val top-1 | Val rel. size | Val coverage | Test rel. size | Test coverage | Test coverage 95% interval (problems) | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-prob. τ 0.5 | Soft size, prob. τ 0.1 | Soft size, prob. τ 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | best (lowest validation loss) | 14 | 0.422 | 0.256 | 0.799 | 0.250 | 0.801 | 0.790–0.813 | 3.80 | 0.439 | 0.715 | 0.842 | 0.926 | 0.270 | 0.474 | 0.501 |
| per-step MLP | highest validation top-1 | 14 | 0.422 | 0.256 | 0.799 | 0.250 | 0.801 | 0.790–0.813 | 3.80 | 0.439 | 0.715 | 0.842 | 0.926 | 0.270 | 0.474 | 0.501 |
| per-step MLP | best by validation set size at α | 24 | 0.418 | 0.250 | 0.797 | 0.249 | 0.802 | 0.791–0.814 | 3.80 | 0.438 | 0.722 | 0.844 | 0.928 | 0.267 | 0.479 | 0.502 |
| per-step MLP | last | 500 | 0.374 | 0.317 | 0.800 | 0.317 | 0.799 | 0.787–0.812 | 4.97 | 0.375 | 0.665 | 0.800 | 0.905 | 0.321 | 0.556 | 0.514 |
| 1-layer Transformer | best (lowest validation loss) | 17 | 0.419 | 0.253 | 0.798 | 0.245 | 0.803 | 0.792–0.815 | 3.72 | 0.439 | 0.721 | 0.846 | 0.928 | 0.264 | 0.479 | 0.502 |
| 1-layer Transformer | highest validation top-1 | 22 | 0.427 | 0.248 | 0.796 | 0.245 | 0.804 | 0.792–0.815 | 3.73 | 0.438 | 0.723 | 0.850 | 0.930 | 0.262 | 0.483 | 0.503 |
| 1-layer Transformer | best by validation set size at α | 27 | 0.425 | 0.246 | 0.796 | 0.243 | 0.799 | 0.787–0.811 | 3.70 | 0.436 | 0.723 | 0.845 | 0.928 | 0.258 | 0.483 | 0.503 |
| 1-layer Transformer | last | 500 | 0.380 | 0.298 | 0.800 | 0.295 | 0.805 | 0.793–0.817 | 4.62 | 0.397 | 0.669 | 0.802 | 0.902 | 0.299 | 0.556 | 0.515 |
| linear probe | best (lowest validation loss) | 88 | 0.396 | 0.282 | 0.801 | 0.273 | 0.805 | 0.793–0.817 | 4.11 | 0.419 | 0.704 | 0.829 | 0.926 | 0.301 | 0.482 | 0.501 |
| linear probe | highest validation top-1 | 202 | 0.398 | 0.280 | 0.799 | 0.277 | 0.809 | 0.797–0.820 | 4.17 | 0.420 | 0.708 | 0.829 | 0.923 | 0.304 | 0.484 | 0.502 |
| linear probe | best by validation set size at α | 250 | 0.393 | 0.278 | 0.796 | 0.276 | 0.807 | 0.795–0.820 | 4.14 | 0.417 | 0.706 | 0.831 | 0.925 | 0.303 | 0.483 | 0.501 |
| linear probe | last | 500 | 0.394 | 0.281 | 0.799 | 0.276 | 0.809 | 0.797–0.821 | 4.15 | 0.417 | 0.706 | 0.830 | 0.924 | 0.303 | 0.483 | 0.501 |

## Checkpoints, qwen3_5_9b

- per-step MLP: last `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/ce_mlp/sweep/qwen3_5_9b.last.pt`; best (lowest validation loss) `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/ce_mlp/sweep/qwen3_5_9b.best_val_loss.pt`; highest validation top-1 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/ce_mlp/sweep/qwen3_5_9b.best_top1.pt`; best by validation set size at α = 0.05 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/ce_mlp/sweep/qwen3_5_9b.best_a0.05.pt`; best by validation set size at α = 0.1 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/ce_mlp/sweep/qwen3_5_9b.best_a0.1.pt`; best by validation set size at α = 0.2 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/ce_mlp/sweep/qwen3_5_9b.best_a0.2.pt`
- 1-layer Transformer: last `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/ce_transformer/sweep/qwen3_5_9b.last.pt`; best (lowest validation loss) `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/ce_transformer/sweep/qwen3_5_9b.best_val_loss.pt`; highest validation top-1 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/ce_transformer/sweep/qwen3_5_9b.best_top1.pt`; best by validation set size at α = 0.05 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/ce_transformer/sweep/qwen3_5_9b.best_a0.05.pt`; best by validation set size at α = 0.1 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/ce_transformer/sweep/qwen3_5_9b.best_a0.1.pt`; best by validation set size at α = 0.2 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/ce_transformer/sweep/qwen3_5_9b.best_a0.2.pt`
- linear probe: last `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/ce_linear/sweep/qwen3_5_9b.last.pt`; best (lowest validation loss) `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/ce_linear/sweep/qwen3_5_9b.best_val_loss.pt`; highest validation top-1 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/ce_linear/sweep/qwen3_5_9b.best_top1.pt`; best by validation set size at α = 0.05 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/ce_linear/sweep/qwen3_5_9b.best_a0.05.pt`; best by validation set size at α = 0.1 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/ce_linear/sweep/qwen3_5_9b.best_a0.1.pt`; best by validation set size at α = 0.2 `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/ce_linear/sweep/qwen3_5_9b.best_a0.2.pt`

## Figures

- `plots/training_curves_logx.png`
- `plots/training_curves_linx.png`
- `plots/step_losses.png`
- `plots/best_vs_last.png`
