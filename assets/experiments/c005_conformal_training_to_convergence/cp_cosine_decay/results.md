# cp_cosine_decay

Cross-entropy from scratch for 500/500 epochs (in the order of the tables), one run per scorer (seed 0, all 10,000 training traces). Epochs count from 1.

**Selection.** *Best* is the epoch with the lowest validation cross-entropy (mean over validation traces of −log π of the true step, model in evaluation mode; ties: the earliest), one checkpoint per run, the same at every α; its sets are still calibrated at each α. Two secondary rows: *highest validation top-1* (ties: the earliest), and *best by validation set size at α*, the epoch with the lowest calibrated relative set size on validation at that α (two fixed halves of the validation split, calibrate on one, score the other, both ways). *Last* is the final epoch.

Test: calibrated on the calibration split at the table's α, evaluated on the test split. Top-k: share of test traces whose true step is among the k highest-scored steps. The soft sizes are the three set-size losses of the campaign at the calibrated test threshold, to compare with the real test relative size.

Convergence of the mean training classification loss per epoch (src/utils/cp_convergence.py): *rel. change* is |mean of the last 10% of epochs − mean of the 10% before| divided by the earlier mean, *abs. change* the signed difference of the two means; the 1% rule is on the relative change. *First N* is the smallest N (at least 10) at which training for N epochs would have met the rule, *stays from N* the smallest N from which every longer run would also have met it.

## Convergence and selected epochs, qwen3_5_9b

| Scorer | Epochs | first N | stays from N | rel. change, last 10% | abs. change, last 10% | converged (1% rule) | Best epoch (lowest validation loss) | Highest validation top-1 epoch | Best epoch by validation set size, α = 0.05 | Best epoch by validation set size, α = 0.1 | Best epoch by validation set size, α = 0.2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 500 | 10 | never | 3.86% | -0.0132 | **no** | 10 | 17 | 5 | 15 | 15 |
| 1-layer Transformer | 500 | 10 | never | 12.85% | -0.0430 | **no** | 7 | 20 | 14 | 4 | 18 |

## α = 0.05, target coverage 0.95, qwen3_5_9b

| Scorer | Checkpoint | Epoch | Val top-1 | Val rel. size | Val coverage | Test rel. size | Test coverage | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-prob. τ 0.5 | Soft size, prob. τ 0.1 | Soft size, prob. τ 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | best (lowest validation loss) | 10 | 0.416 | 0.598 | 0.949 | 0.562 | 0.940 | 10.43 | 0.400 | 0.660 | 0.766 | 0.868 | 0.551 | 0.570 | 0.511 |
| per-step MLP | highest validation top-1 | 17 | 0.422 | 0.587 | 0.950 | 0.531 | 0.926 | 9.86 | 0.398 | 0.650 | 0.773 | 0.882 | 0.525 | 0.567 | 0.511 |
| per-step MLP | best by validation set size at α | 5 | 0.398 | 0.584 | 0.943 | 0.586 | 0.951 | 10.86 | 0.411 | 0.664 | 0.782 | 0.874 | 0.573 | 0.572 | 0.510 |
| per-step MLP | last | 500 | 0.360 | 0.689 | 0.948 | 0.635 | 0.943 | 11.99 | 0.367 | 0.613 | 0.739 | 0.848 | 0.633 | 0.549 | 0.513 |
| 1-layer Transformer | best (lowest validation loss) | 7 | 0.410 | 0.572 | 0.950 | 0.533 | 0.942 | 9.88 | 0.407 | 0.683 | 0.780 | 0.882 | 0.531 | 0.567 | 0.511 |
| 1-layer Transformer | highest validation top-1 | 20 | 0.434 | 0.577 | 0.944 | 0.560 | 0.940 | 10.46 | 0.408 | 0.641 | 0.765 | 0.873 | 0.562 | 0.572 | 0.512 |
| 1-layer Transformer | best by validation set size at α | 14 | 0.417 | 0.557 | 0.944 | 0.556 | 0.943 | 10.35 | 0.416 | 0.666 | 0.771 | 0.870 | 0.557 | 0.571 | 0.512 |
| 1-layer Transformer | last | 500 | 0.380 | 0.629 | 0.953 | 0.621 | 0.934 | 11.80 | 0.374 | 0.637 | 0.763 | 0.868 | 0.622 | 0.550 | 0.513 |

## α = 0.1, target coverage 0.9, qwen3_5_9b

| Scorer | Checkpoint | Epoch | Val top-1 | Val rel. size | Val coverage | Test rel. size | Test coverage | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-prob. τ 0.5 | Soft size, prob. τ 0.1 | Soft size, prob. τ 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | best (lowest validation loss) | 10 | 0.416 | 0.459 | 0.905 | 0.426 | 0.884 | 7.82 | 0.400 | 0.660 | 0.766 | 0.868 | 0.431 | 0.548 | 0.508 |
| per-step MLP | highest validation top-1 | 17 | 0.422 | 0.465 | 0.907 | 0.429 | 0.898 | 7.90 | 0.398 | 0.650 | 0.773 | 0.882 | 0.429 | 0.549 | 0.509 |
| per-step MLP | best by validation set size at α | 15 | 0.415 | 0.440 | 0.901 | 0.430 | 0.891 | 7.92 | 0.405 | 0.659 | 0.766 | 0.872 | 0.434 | 0.550 | 0.509 |
| per-step MLP | last | 500 | 0.360 | 0.529 | 0.896 | 0.535 | 0.900 | 10.10 | 0.367 | 0.613 | 0.739 | 0.848 | 0.534 | 0.549 | 0.513 |
| 1-layer Transformer | best (lowest validation loss) | 7 | 0.410 | 0.438 | 0.903 | 0.419 | 0.893 | 7.69 | 0.407 | 0.683 | 0.780 | 0.882 | 0.427 | 0.549 | 0.509 |
| 1-layer Transformer | highest validation top-1 | 20 | 0.434 | 0.463 | 0.901 | 0.436 | 0.895 | 8.10 | 0.408 | 0.641 | 0.765 | 0.873 | 0.440 | 0.560 | 0.511 |
| 1-layer Transformer | best by validation set size at α | 4 | 0.423 | 0.428 | 0.899 | 0.465 | 0.904 | 8.59 | 0.403 | 0.677 | 0.769 | 0.862 | 0.469 | 0.555 | 0.509 |
| 1-layer Transformer | last | 500 | 0.380 | 0.488 | 0.902 | 0.489 | 0.906 | 9.22 | 0.374 | 0.637 | 0.763 | 0.868 | 0.490 | 0.550 | 0.513 |

## α = 0.2, target coverage 0.8, qwen3_5_9b

| Scorer | Checkpoint | Epoch | Val top-1 | Val rel. size | Val coverage | Test rel. size | Test coverage | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-prob. τ 0.5 | Soft size, prob. τ 0.1 | Soft size, prob. τ 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | best (lowest validation loss) | 10 | 0.416 | 0.263 | 0.803 | 0.275 | 0.793 | 4.98 | 0.400 | 0.660 | 0.766 | 0.868 | 0.295 | 0.496 | 0.503 |
| per-step MLP | highest validation top-1 | 17 | 0.422 | 0.285 | 0.804 | 0.277 | 0.799 | 5.06 | 0.398 | 0.650 | 0.773 | 0.882 | 0.294 | 0.500 | 0.503 |
| per-step MLP | best by validation set size at α | 15 | 0.415 | 0.254 | 0.800 | 0.270 | 0.786 | 4.91 | 0.405 | 0.659 | 0.766 | 0.872 | 0.288 | 0.494 | 0.502 |
| per-step MLP | last | 500 | 0.360 | 0.351 | 0.800 | 0.379 | 0.809 | 7.14 | 0.367 | 0.613 | 0.739 | 0.848 | 0.381 | 0.548 | 0.513 |
| 1-layer Transformer | best (lowest validation loss) | 7 | 0.410 | 0.270 | 0.806 | 0.255 | 0.786 | 4.63 | 0.407 | 0.683 | 0.780 | 0.882 | 0.280 | 0.494 | 0.503 |
| 1-layer Transformer | highest validation top-1 | 20 | 0.434 | 0.289 | 0.804 | 0.290 | 0.811 | 5.34 | 0.408 | 0.641 | 0.765 | 0.873 | 0.300 | 0.526 | 0.507 |
| 1-layer Transformer | best by validation set size at α | 18 | 0.425 | 0.254 | 0.785 | 0.274 | 0.799 | 5.02 | 0.420 | 0.675 | 0.791 | 0.875 | 0.288 | 0.521 | 0.507 |
| 1-layer Transformer | last | 500 | 0.380 | 0.304 | 0.803 | 0.328 | 0.813 | 6.14 | 0.374 | 0.637 | 0.763 | 0.868 | 0.330 | 0.549 | 0.513 |

## Checkpoints, qwen3_5_9b

- per-step MLP: last `assets/experiments/c005_conformal_training_to_convergence/cp_cosine_decay/ce_mlp/sweep/qwen3_5_9b.last.pt`; best (lowest validation loss) `assets/experiments/c005_conformal_training_to_convergence/cp_cosine_decay/ce_mlp/sweep/qwen3_5_9b.best_val_loss.pt`; highest validation top-1 `assets/experiments/c005_conformal_training_to_convergence/cp_cosine_decay/ce_mlp/sweep/qwen3_5_9b.best_top1.pt`; best by validation set size at α = 0.05 `assets/experiments/c005_conformal_training_to_convergence/cp_cosine_decay/ce_mlp/sweep/qwen3_5_9b.best_a0.05.pt`; best by validation set size at α = 0.1 `assets/experiments/c005_conformal_training_to_convergence/cp_cosine_decay/ce_mlp/sweep/qwen3_5_9b.best_a0.1.pt`; best by validation set size at α = 0.2 `assets/experiments/c005_conformal_training_to_convergence/cp_cosine_decay/ce_mlp/sweep/qwen3_5_9b.best_a0.2.pt`
- 1-layer Transformer: last `assets/experiments/c005_conformal_training_to_convergence/cp_cosine_decay/ce_transformer/sweep/qwen3_5_9b.last.pt`; best (lowest validation loss) `assets/experiments/c005_conformal_training_to_convergence/cp_cosine_decay/ce_transformer/sweep/qwen3_5_9b.best_val_loss.pt`; highest validation top-1 `assets/experiments/c005_conformal_training_to_convergence/cp_cosine_decay/ce_transformer/sweep/qwen3_5_9b.best_top1.pt`; best by validation set size at α = 0.05 `assets/experiments/c005_conformal_training_to_convergence/cp_cosine_decay/ce_transformer/sweep/qwen3_5_9b.best_a0.05.pt`; best by validation set size at α = 0.1 `assets/experiments/c005_conformal_training_to_convergence/cp_cosine_decay/ce_transformer/sweep/qwen3_5_9b.best_a0.1.pt`; best by validation set size at α = 0.2 `assets/experiments/c005_conformal_training_to_convergence/cp_cosine_decay/ce_transformer/sweep/qwen3_5_9b.best_a0.2.pt`

## Figures

- `plots/training_curves.png`
- `plots/step_losses.png`
- `plots/best_vs_last.png`
