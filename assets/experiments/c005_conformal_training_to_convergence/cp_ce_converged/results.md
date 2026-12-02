# cp_ce_converged

Cross-entropy from scratch for 500/500/200 epochs (in the order of the tables), one run per scorer (seed 0, all 10,000 training traces). Epochs count from 1.

**Selection.** *Best* is the epoch with the lowest validation cross-entropy (mean over validation traces of −log π of the true step, model in evaluation mode; ties: the earliest), one checkpoint per run, the same at every α; its sets are still calibrated at each α. Two secondary rows: *highest validation top-1* (ties: the earliest), and *best by validation set size at α*, the epoch with the lowest calibrated relative set size on validation at that α (two fixed halves of the validation split, calibrate on one, score the other, both ways). *Last* is the final epoch.

Test: calibrated on the calibration split at the table's α, evaluated on the test split. Top-k: share of test traces whose true step is among the k highest-scored steps. The soft sizes are the three set-size losses of the campaign at the calibrated test threshold, to compare with the real test relative size.

Convergence of the mean training classification loss per epoch (src/utils/cp_convergence.py): *rel. change* is |mean of the last 10% of epochs − mean of the 10% before| divided by the earlier mean, *abs. change* the signed difference of the two means; the 1% rule is on the relative change. *First N* is the smallest N (at least 10) at which training for N epochs would have met the rule, *stays from N* the smallest N from which every longer run would also have met it.

## Convergence and selected epochs, qwen3_5_9b

| Scorer | Epochs | first N | stays from N | rel. change, last 10% | abs. change, last 10% | converged (1% rule) | Best epoch (lowest validation loss) | Highest validation top-1 epoch | Best epoch by validation set size, α = 0.05 | Best epoch by validation set size, α = 0.1 | Best epoch by validation set size, α = 0.2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 500 | 10 | never | 2.29% | -0.0120 | **no** | 10 | 17 | 5 | 15 | 15 |
| 1-layer Transformer | 500 | 10 | never | 1.24% | -0.0095 | **no** | 7 | 20 | 14 | 4 | 18 |
| linear probe | 200 | 10 | 18 | 0.12% | -0.0021 | yes | 9 | 11 | 5 | 5 | 18 |

## α = 0.05, target coverage 0.95, qwen3_5_9b

| Scorer | Checkpoint | Epoch | Val top-1 | Val rel. size | Val coverage | Test rel. size | Test coverage | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-prob. τ 0.5 | Soft size, prob. τ 0.1 | Soft size, prob. τ 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | best (lowest validation loss) | 10 | 0.416 | 0.598 | 0.949 | 0.562 | 0.940 | 10.43 | 0.400 | 0.660 | 0.766 | 0.868 | 0.551 | 0.570 | 0.511 |
| per-step MLP | highest validation top-1 | 17 | 0.423 | 0.588 | 0.950 | 0.531 | 0.926 | 9.86 | 0.397 | 0.650 | 0.773 | 0.882 | 0.525 | 0.567 | 0.511 |
| per-step MLP | best by validation set size at α | 5 | 0.398 | 0.584 | 0.943 | 0.586 | 0.951 | 10.86 | 0.411 | 0.664 | 0.782 | 0.874 | 0.573 | 0.572 | 0.510 |
| per-step MLP | last | 500 | 0.342 | 0.700 | 0.948 | 0.664 | 0.953 | 12.44 | 0.364 | 0.603 | 0.734 | 0.849 | 0.662 | 0.557 | 0.513 |
| 1-layer Transformer | best (lowest validation loss) | 7 | 0.410 | 0.572 | 0.950 | 0.533 | 0.942 | 9.88 | 0.407 | 0.683 | 0.780 | 0.882 | 0.531 | 0.567 | 0.511 |
| 1-layer Transformer | highest validation top-1 | 20 | 0.434 | 0.578 | 0.944 | 0.560 | 0.940 | 10.46 | 0.408 | 0.641 | 0.765 | 0.873 | 0.562 | 0.572 | 0.512 |
| 1-layer Transformer | best by validation set size at α | 14 | 0.417 | 0.557 | 0.944 | 0.556 | 0.943 | 10.36 | 0.416 | 0.666 | 0.771 | 0.870 | 0.557 | 0.571 | 0.512 |
| 1-layer Transformer | last | 500 | 0.371 | 0.599 | 0.944 | 0.651 | 0.948 | 12.40 | 0.387 | 0.633 | 0.767 | 0.874 | 0.649 | 0.561 | 0.513 |
| linear probe | best (lowest validation loss) | 9 | 0.380 | 0.653 | 0.949 | 0.622 | 0.934 | 11.46 | 0.365 | 0.644 | 0.765 | 0.876 | 0.603 | 0.576 | 0.511 |
| linear probe | highest validation top-1 | 11 | 0.381 | 0.651 | 0.946 | 0.658 | 0.946 | 12.13 | 0.362 | 0.643 | 0.754 | 0.866 | 0.637 | 0.580 | 0.511 |
| linear probe | best by validation set size at α | 5 | 0.374 | 0.639 | 0.950 | 0.621 | 0.944 | 11.41 | 0.365 | 0.644 | 0.757 | 0.873 | 0.599 | 0.575 | 0.510 |
| linear probe | last | 200 | 0.357 | 0.677 | 0.946 | 0.628 | 0.937 | 11.59 | 0.337 | 0.627 | 0.753 | 0.861 | 0.613 | 0.579 | 0.512 |

## α = 0.1, target coverage 0.9, qwen3_5_9b

| Scorer | Checkpoint | Epoch | Val top-1 | Val rel. size | Val coverage | Test rel. size | Test coverage | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-prob. τ 0.5 | Soft size, prob. τ 0.1 | Soft size, prob. τ 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | best (lowest validation loss) | 10 | 0.416 | 0.459 | 0.905 | 0.426 | 0.884 | 7.82 | 0.400 | 0.660 | 0.766 | 0.868 | 0.431 | 0.548 | 0.508 |
| per-step MLP | highest validation top-1 | 17 | 0.423 | 0.465 | 0.907 | 0.429 | 0.899 | 7.90 | 0.397 | 0.650 | 0.773 | 0.882 | 0.429 | 0.549 | 0.509 |
| per-step MLP | best by validation set size at α | 15 | 0.415 | 0.440 | 0.901 | 0.430 | 0.891 | 7.92 | 0.405 | 0.659 | 0.766 | 0.872 | 0.434 | 0.550 | 0.509 |
| per-step MLP | last | 500 | 0.342 | 0.527 | 0.888 | 0.537 | 0.903 | 10.05 | 0.364 | 0.603 | 0.734 | 0.849 | 0.535 | 0.557 | 0.513 |
| 1-layer Transformer | best (lowest validation loss) | 7 | 0.410 | 0.438 | 0.903 | 0.419 | 0.893 | 7.70 | 0.407 | 0.683 | 0.780 | 0.882 | 0.427 | 0.549 | 0.509 |
| 1-layer Transformer | highest validation top-1 | 20 | 0.434 | 0.463 | 0.901 | 0.436 | 0.895 | 8.10 | 0.408 | 0.641 | 0.765 | 0.873 | 0.440 | 0.560 | 0.511 |
| 1-layer Transformer | best by validation set size at α | 4 | 0.423 | 0.428 | 0.899 | 0.465 | 0.904 | 8.59 | 0.403 | 0.677 | 0.769 | 0.862 | 0.469 | 0.555 | 0.509 |
| 1-layer Transformer | last | 500 | 0.371 | 0.459 | 0.899 | 0.512 | 0.912 | 9.69 | 0.387 | 0.633 | 0.767 | 0.874 | 0.512 | 0.560 | 0.513 |
| linear probe | best (lowest validation loss) | 9 | 0.380 | 0.510 | 0.905 | 0.479 | 0.902 | 8.76 | 0.365 | 0.644 | 0.765 | 0.876 | 0.478 | 0.555 | 0.509 |
| linear probe | highest validation top-1 | 11 | 0.381 | 0.506 | 0.898 | 0.454 | 0.890 | 8.29 | 0.362 | 0.643 | 0.754 | 0.866 | 0.457 | 0.552 | 0.508 |
| linear probe | best by validation set size at α | 5 | 0.374 | 0.484 | 0.900 | 0.456 | 0.892 | 8.32 | 0.365 | 0.644 | 0.757 | 0.873 | 0.458 | 0.548 | 0.508 |
| linear probe | last | 200 | 0.357 | 0.542 | 0.900 | 0.487 | 0.889 | 8.93 | 0.337 | 0.627 | 0.753 | 0.861 | 0.486 | 0.563 | 0.510 |

## α = 0.2, target coverage 0.8, qwen3_5_9b

| Scorer | Checkpoint | Epoch | Val top-1 | Val rel. size | Val coverage | Test rel. size | Test coverage | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-prob. τ 0.5 | Soft size, prob. τ 0.1 | Soft size, prob. τ 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | best (lowest validation loss) | 10 | 0.416 | 0.263 | 0.803 | 0.275 | 0.793 | 4.98 | 0.400 | 0.660 | 0.766 | 0.868 | 0.295 | 0.496 | 0.503 |
| per-step MLP | highest validation top-1 | 17 | 0.423 | 0.285 | 0.804 | 0.277 | 0.799 | 5.06 | 0.397 | 0.650 | 0.773 | 0.882 | 0.294 | 0.500 | 0.503 |
| per-step MLP | best by validation set size at α | 15 | 0.415 | 0.254 | 0.800 | 0.270 | 0.786 | 4.91 | 0.405 | 0.659 | 0.766 | 0.872 | 0.288 | 0.494 | 0.502 |
| per-step MLP | last | 500 | 0.342 | 0.322 | 0.798 | 0.370 | 0.825 | 6.88 | 0.364 | 0.603 | 0.734 | 0.849 | 0.373 | 0.554 | 0.513 |
| 1-layer Transformer | best (lowest validation loss) | 7 | 0.410 | 0.270 | 0.806 | 0.255 | 0.786 | 4.63 | 0.407 | 0.683 | 0.780 | 0.882 | 0.280 | 0.494 | 0.503 |
| 1-layer Transformer | highest validation top-1 | 20 | 0.434 | 0.289 | 0.804 | 0.291 | 0.811 | 5.35 | 0.408 | 0.641 | 0.765 | 0.873 | 0.301 | 0.526 | 0.507 |
| 1-layer Transformer | best by validation set size at α | 18 | 0.425 | 0.253 | 0.785 | 0.274 | 0.799 | 5.02 | 0.420 | 0.676 | 0.791 | 0.876 | 0.288 | 0.521 | 0.507 |
| 1-layer Transformer | last | 500 | 0.371 | 0.315 | 0.798 | 0.305 | 0.819 | 5.64 | 0.387 | 0.633 | 0.767 | 0.874 | 0.311 | 0.551 | 0.512 |
| linear probe | best (lowest validation loss) | 9 | 0.380 | 0.290 | 0.804 | 0.284 | 0.788 | 5.14 | 0.365 | 0.644 | 0.765 | 0.876 | 0.308 | 0.495 | 0.502 |
| linear probe | highest validation top-1 | 11 | 0.381 | 0.289 | 0.803 | 0.292 | 0.796 | 5.30 | 0.362 | 0.643 | 0.754 | 0.866 | 0.312 | 0.501 | 0.503 |
| linear probe | best by validation set size at α | 18 | 0.362 | 0.283 | 0.797 | 0.284 | 0.780 | 5.16 | 0.369 | 0.633 | 0.758 | 0.874 | 0.304 | 0.497 | 0.502 |
| linear probe | last | 200 | 0.357 | 0.323 | 0.800 | 0.308 | 0.790 | 5.61 | 0.337 | 0.627 | 0.753 | 0.861 | 0.321 | 0.515 | 0.505 |

## Checkpoints, qwen3_5_9b

- per-step MLP: last `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/ce_mlp/sweep/qwen3_5_9b.last.pt`; best (lowest validation loss) `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/ce_mlp/sweep/qwen3_5_9b.best_val_loss.pt`; highest validation top-1 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/ce_mlp/sweep/qwen3_5_9b.best_top1.pt`; best by validation set size at α = 0.05 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/ce_mlp/sweep/qwen3_5_9b.best_a0.05.pt`; best by validation set size at α = 0.1 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/ce_mlp/sweep/qwen3_5_9b.best_a0.1.pt`; best by validation set size at α = 0.2 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/ce_mlp/sweep/qwen3_5_9b.best_a0.2.pt`
- 1-layer Transformer: last `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/ce_transformer/sweep/qwen3_5_9b.last.pt`; best (lowest validation loss) `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/ce_transformer/sweep/qwen3_5_9b.best_val_loss.pt`; highest validation top-1 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/ce_transformer/sweep/qwen3_5_9b.best_top1.pt`; best by validation set size at α = 0.05 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/ce_transformer/sweep/qwen3_5_9b.best_a0.05.pt`; best by validation set size at α = 0.1 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/ce_transformer/sweep/qwen3_5_9b.best_a0.1.pt`; best by validation set size at α = 0.2 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/ce_transformer/sweep/qwen3_5_9b.best_a0.2.pt`
- linear probe: last `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/ce_linear/sweep/qwen3_5_9b.last.pt`; best (lowest validation loss) `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/ce_linear/sweep/qwen3_5_9b.best_val_loss.pt`; highest validation top-1 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/ce_linear/sweep/qwen3_5_9b.best_top1.pt`; best by validation set size at α = 0.05 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/ce_linear/sweep/qwen3_5_9b.best_a0.05.pt`; best by validation set size at α = 0.1 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/ce_linear/sweep/qwen3_5_9b.best_a0.1.pt`; best by validation set size at α = 0.2 `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/ce_linear/sweep/qwen3_5_9b.best_a0.2.pt`

## Figures

- `plots/training_curves.png`
- `plots/step_losses.png`
- `plots/best_vs_last.png`
