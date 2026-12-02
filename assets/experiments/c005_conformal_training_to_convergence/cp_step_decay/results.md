# cp_step_decay

Cross-entropy from scratch for 200/200/1000/1000/500/500 epochs (in the order of the tables), one run per scorer (seed 0, all 10,000 training traces). Epochs count from 1.

**Selection.** *Best* is the epoch with the lowest validation cross-entropy (mean over validation traces of −log π of the true step, model in evaluation mode; ties: the earliest), one checkpoint per run, the same at every α; its sets are still calibrated at each α. Two secondary rows: *highest validation top-1* (ties: the earliest), and *best by validation set size at α*, the epoch with the lowest calibrated relative set size on validation at that α (two fixed halves of the validation split, calibrate on one, score the other, both ways). *Last* is the final epoch.

Test: calibrated on the calibration split at the table's α, evaluated on the test split. Top-k: share of test traces whose true step is among the k highest-scored steps. The soft sizes are the three set-size losses of the campaign at the calibrated test threshold, to compare with the real test relative size.

Convergence of the mean training classification loss per epoch (src/utils/cp_convergence.py): *rel. change* is |mean of the last 10% of epochs − mean of the 10% before| divided by the earlier mean, *abs. change* the signed difference of the two means; the 1% rule is on the relative change. *First N* is the smallest N (at least 10) at which training for N epochs would have met the rule, *stays from N* the smallest N from which every longer run would also have met it.

## Convergence and selected epochs, qwen3_5_9b

| Scorer | Epochs | first N | stays from N | rel. change, last 10% | abs. change, last 10% | converged (1% rule) | Best epoch (lowest validation loss) | Highest validation top-1 epoch | Best epoch by validation set size, α = 0.05 | Best epoch by validation set size, α = 0.1 | Best epoch by validation set size, α = 0.2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP, 200 epochs | 200 | 10 | 187 | 0.21% | -0.0015 | yes | 10 | 17 | 5 | 15 | 15 |
| 1-layer Transformer, 200 epochs | 200 | 10 | never | 1.38% | -0.0072 | **no** | 7 | 20 | 14 | 4 | 18 |
| per-step MLP, 1,000 epochs | 1000 | 10 | never | 1.75% | -0.0046 | **no** | 10 | 17 | 5 | 15 | 15 |
| 1-layer Transformer, 1,000 epochs | 1000 | 10 | never | 3.37% | -0.0096 | **no** | 7 | 20 | 14 | 4 | 18 |
| per-step MLP, 500 epochs | 500 | 10 | never | 1.10% | -0.0042 | **no** | 10 | 17 | 5 | 15 | 15 |
| 1-layer Transformer, 500 epochs | 500 | 10 | never | 3.20% | -0.0117 | **no** | 7 | 20 | 14 | 4 | 18 |

## α = 0.05, target coverage 0.95, qwen3_5_9b

| Scorer | Checkpoint | Epoch | Val top-1 | Val rel. size | Val coverage | Test rel. size | Test coverage | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-prob. τ 0.5 | Soft size, prob. τ 0.1 | Soft size, prob. τ 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP, 200 epochs | best (lowest validation loss) | 10 | 0.416 | 0.598 | 0.949 | 0.562 | 0.940 | 10.43 | 0.400 | 0.660 | 0.766 | 0.868 | 0.551 | 0.570 | 0.511 |
| per-step MLP, 200 epochs | highest validation top-1 | 17 | 0.423 | 0.588 | 0.950 | 0.531 | 0.926 | 9.86 | 0.397 | 0.650 | 0.773 | 0.882 | 0.525 | 0.567 | 0.511 |
| per-step MLP, 200 epochs | best by validation set size at α | 5 | 0.398 | 0.584 | 0.943 | 0.586 | 0.951 | 10.86 | 0.411 | 0.664 | 0.782 | 0.874 | 0.573 | 0.572 | 0.510 |
| per-step MLP, 200 epochs | last | 200 | 0.382 | 0.690 | 0.950 | 0.636 | 0.938 | 12.04 | 0.374 | 0.613 | 0.740 | 0.844 | 0.632 | 0.558 | 0.513 |
| 1-layer Transformer, 200 epochs | best (lowest validation loss) | 7 | 0.410 | 0.572 | 0.950 | 0.533 | 0.942 | 9.88 | 0.407 | 0.683 | 0.780 | 0.882 | 0.531 | 0.567 | 0.511 |
| 1-layer Transformer, 200 epochs | highest validation top-1 | 20 | 0.434 | 0.578 | 0.944 | 0.560 | 0.940 | 10.46 | 0.408 | 0.641 | 0.765 | 0.873 | 0.562 | 0.572 | 0.512 |
| 1-layer Transformer, 200 epochs | best by validation set size at α | 14 | 0.417 | 0.557 | 0.944 | 0.556 | 0.943 | 10.36 | 0.416 | 0.666 | 0.771 | 0.870 | 0.557 | 0.571 | 0.512 |
| 1-layer Transformer, 200 epochs | last | 200 | 0.407 | 0.638 | 0.954 | 0.625 | 0.941 | 11.84 | 0.390 | 0.629 | 0.762 | 0.851 | 0.623 | 0.555 | 0.513 |
| per-step MLP, 1,000 epochs | best (lowest validation loss) | 10 | 0.416 | 0.598 | 0.949 | 0.562 | 0.940 | 10.43 | 0.400 | 0.660 | 0.766 | 0.868 | 0.551 | 0.570 | 0.511 |
| per-step MLP, 1,000 epochs | highest validation top-1 | 17 | 0.423 | 0.588 | 0.950 | 0.531 | 0.926 | 9.86 | 0.397 | 0.650 | 0.773 | 0.882 | 0.525 | 0.567 | 0.511 |
| per-step MLP, 1,000 epochs | best by validation set size at α | 5 | 0.398 | 0.584 | 0.943 | 0.586 | 0.951 | 10.86 | 0.411 | 0.664 | 0.782 | 0.874 | 0.573 | 0.572 | 0.510 |
| per-step MLP, 1,000 epochs | last | 1000 | 0.337 | 0.688 | 0.943 | 0.641 | 0.939 | 12.08 | 0.357 | 0.604 | 0.728 | 0.849 | 0.639 | 0.550 | 0.513 |
| 1-layer Transformer, 1,000 epochs | best (lowest validation loss) | 7 | 0.410 | 0.572 | 0.950 | 0.533 | 0.942 | 9.88 | 0.407 | 0.683 | 0.780 | 0.882 | 0.531 | 0.567 | 0.511 |
| 1-layer Transformer, 1,000 epochs | highest validation top-1 | 20 | 0.434 | 0.578 | 0.944 | 0.560 | 0.940 | 10.46 | 0.408 | 0.641 | 0.765 | 0.873 | 0.562 | 0.572 | 0.512 |
| 1-layer Transformer, 1,000 epochs | best by validation set size at α | 14 | 0.417 | 0.557 | 0.944 | 0.556 | 0.943 | 10.36 | 0.416 | 0.666 | 0.771 | 0.870 | 0.557 | 0.571 | 0.512 |
| 1-layer Transformer, 1,000 epochs | last | 1000 | 0.375 | 0.621 | 0.948 | 0.643 | 0.947 | 12.27 | 0.387 | 0.651 | 0.769 | 0.874 | 0.642 | 0.549 | 0.513 |
| per-step MLP, 500 epochs | best (lowest validation loss) | 10 | 0.416 | 0.598 | 0.949 | 0.562 | 0.940 | 10.43 | 0.400 | 0.660 | 0.766 | 0.868 | 0.551 | 0.570 | 0.511 |
| per-step MLP, 500 epochs | highest validation top-1 | 17 | 0.423 | 0.588 | 0.950 | 0.531 | 0.926 | 9.86 | 0.397 | 0.650 | 0.773 | 0.882 | 0.525 | 0.567 | 0.511 |
| per-step MLP, 500 epochs | best by validation set size at α | 5 | 0.398 | 0.584 | 0.943 | 0.586 | 0.951 | 10.86 | 0.411 | 0.664 | 0.782 | 0.874 | 0.573 | 0.572 | 0.510 |
| per-step MLP, 500 epochs | last | 500 | 0.357 | 0.673 | 0.944 | 0.645 | 0.939 | 12.18 | 0.375 | 0.609 | 0.731 | 0.845 | 0.644 | 0.551 | 0.513 |
| 1-layer Transformer, 500 epochs | best (lowest validation loss) | 7 | 0.410 | 0.572 | 0.950 | 0.533 | 0.942 | 9.88 | 0.407 | 0.683 | 0.780 | 0.882 | 0.531 | 0.567 | 0.511 |
| 1-layer Transformer, 500 epochs | highest validation top-1 | 20 | 0.434 | 0.578 | 0.944 | 0.560 | 0.940 | 10.46 | 0.408 | 0.641 | 0.765 | 0.873 | 0.562 | 0.572 | 0.512 |
| 1-layer Transformer, 500 epochs | best by validation set size at α | 14 | 0.417 | 0.557 | 0.944 | 0.556 | 0.943 | 10.36 | 0.416 | 0.666 | 0.771 | 0.870 | 0.557 | 0.571 | 0.512 |
| 1-layer Transformer, 500 epochs | last | 500 | 0.386 | 0.664 | 0.959 | 0.601 | 0.929 | 11.44 | 0.368 | 0.636 | 0.762 | 0.861 | 0.602 | 0.550 | 0.513 |

## α = 0.1, target coverage 0.9, qwen3_5_9b

| Scorer | Checkpoint | Epoch | Val top-1 | Val rel. size | Val coverage | Test rel. size | Test coverage | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-prob. τ 0.5 | Soft size, prob. τ 0.1 | Soft size, prob. τ 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP, 200 epochs | best (lowest validation loss) | 10 | 0.416 | 0.459 | 0.905 | 0.426 | 0.884 | 7.82 | 0.400 | 0.660 | 0.766 | 0.868 | 0.431 | 0.548 | 0.508 |
| per-step MLP, 200 epochs | highest validation top-1 | 17 | 0.423 | 0.465 | 0.907 | 0.429 | 0.899 | 7.90 | 0.397 | 0.650 | 0.773 | 0.882 | 0.429 | 0.549 | 0.509 |
| per-step MLP, 200 epochs | best by validation set size at α | 15 | 0.415 | 0.440 | 0.901 | 0.430 | 0.891 | 7.92 | 0.405 | 0.659 | 0.766 | 0.872 | 0.434 | 0.550 | 0.509 |
| per-step MLP, 200 epochs | last | 200 | 0.382 | 0.537 | 0.902 | 0.523 | 0.902 | 9.86 | 0.374 | 0.613 | 0.740 | 0.844 | 0.523 | 0.557 | 0.513 |
| 1-layer Transformer, 200 epochs | best (lowest validation loss) | 7 | 0.410 | 0.438 | 0.903 | 0.419 | 0.893 | 7.70 | 0.407 | 0.683 | 0.780 | 0.882 | 0.427 | 0.549 | 0.509 |
| 1-layer Transformer, 200 epochs | highest validation top-1 | 20 | 0.434 | 0.463 | 0.901 | 0.436 | 0.895 | 8.10 | 0.408 | 0.641 | 0.765 | 0.873 | 0.440 | 0.560 | 0.511 |
| 1-layer Transformer, 200 epochs | best by validation set size at α | 4 | 0.423 | 0.428 | 0.899 | 0.465 | 0.904 | 8.59 | 0.403 | 0.677 | 0.769 | 0.862 | 0.469 | 0.555 | 0.509 |
| 1-layer Transformer, 200 epochs | last | 200 | 0.407 | 0.504 | 0.902 | 0.497 | 0.895 | 9.39 | 0.390 | 0.629 | 0.762 | 0.851 | 0.498 | 0.554 | 0.513 |
| per-step MLP, 1,000 epochs | best (lowest validation loss) | 10 | 0.416 | 0.459 | 0.905 | 0.426 | 0.884 | 7.82 | 0.400 | 0.660 | 0.766 | 0.868 | 0.431 | 0.548 | 0.508 |
| per-step MLP, 1,000 epochs | highest validation top-1 | 17 | 0.423 | 0.465 | 0.907 | 0.429 | 0.899 | 7.90 | 0.397 | 0.650 | 0.773 | 0.882 | 0.429 | 0.549 | 0.509 |
| per-step MLP, 1,000 epochs | best by validation set size at α | 15 | 0.415 | 0.440 | 0.901 | 0.430 | 0.891 | 7.92 | 0.405 | 0.659 | 0.766 | 0.872 | 0.434 | 0.550 | 0.509 |
| per-step MLP, 1,000 epochs | last | 1000 | 0.337 | 0.535 | 0.895 | 0.526 | 0.900 | 9.90 | 0.357 | 0.604 | 0.728 | 0.849 | 0.526 | 0.550 | 0.513 |
| 1-layer Transformer, 1,000 epochs | best (lowest validation loss) | 7 | 0.410 | 0.438 | 0.903 | 0.419 | 0.893 | 7.70 | 0.407 | 0.683 | 0.780 | 0.882 | 0.427 | 0.549 | 0.509 |
| 1-layer Transformer, 1,000 epochs | highest validation top-1 | 20 | 0.434 | 0.463 | 0.901 | 0.436 | 0.895 | 8.10 | 0.408 | 0.641 | 0.765 | 0.873 | 0.440 | 0.560 | 0.511 |
| 1-layer Transformer, 1,000 epochs | best by validation set size at α | 4 | 0.423 | 0.428 | 0.899 | 0.465 | 0.904 | 8.59 | 0.403 | 0.677 | 0.769 | 0.862 | 0.469 | 0.555 | 0.509 |
| 1-layer Transformer, 1,000 epochs | last | 1000 | 0.375 | 0.484 | 0.900 | 0.510 | 0.905 | 9.65 | 0.387 | 0.651 | 0.769 | 0.874 | 0.513 | 0.549 | 0.513 |
| per-step MLP, 500 epochs | best (lowest validation loss) | 10 | 0.416 | 0.459 | 0.905 | 0.426 | 0.884 | 7.82 | 0.400 | 0.660 | 0.766 | 0.868 | 0.431 | 0.548 | 0.508 |
| per-step MLP, 500 epochs | highest validation top-1 | 17 | 0.423 | 0.465 | 0.907 | 0.429 | 0.899 | 7.90 | 0.397 | 0.650 | 0.773 | 0.882 | 0.429 | 0.549 | 0.509 |
| per-step MLP, 500 epochs | best by validation set size at α | 15 | 0.415 | 0.440 | 0.901 | 0.430 | 0.891 | 7.92 | 0.405 | 0.659 | 0.766 | 0.872 | 0.434 | 0.550 | 0.509 |
| per-step MLP, 500 epochs | last | 500 | 0.357 | 0.519 | 0.893 | 0.526 | 0.895 | 9.91 | 0.375 | 0.609 | 0.731 | 0.845 | 0.525 | 0.551 | 0.513 |
| 1-layer Transformer, 500 epochs | best (lowest validation loss) | 7 | 0.410 | 0.438 | 0.903 | 0.419 | 0.893 | 7.70 | 0.407 | 0.683 | 0.780 | 0.882 | 0.427 | 0.549 | 0.509 |
| 1-layer Transformer, 500 epochs | highest validation top-1 | 20 | 0.434 | 0.463 | 0.901 | 0.436 | 0.895 | 8.10 | 0.408 | 0.641 | 0.765 | 0.873 | 0.440 | 0.560 | 0.511 |
| 1-layer Transformer, 500 epochs | best by validation set size at α | 4 | 0.423 | 0.428 | 0.899 | 0.465 | 0.904 | 8.59 | 0.403 | 0.677 | 0.769 | 0.862 | 0.469 | 0.555 | 0.509 |
| 1-layer Transformer, 500 epochs | last | 500 | 0.386 | 0.480 | 0.901 | 0.492 | 0.899 | 9.29 | 0.368 | 0.636 | 0.762 | 0.861 | 0.493 | 0.550 | 0.513 |

## α = 0.2, target coverage 0.8, qwen3_5_9b

| Scorer | Checkpoint | Epoch | Val top-1 | Val rel. size | Val coverage | Test rel. size | Test coverage | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-prob. τ 0.5 | Soft size, prob. τ 0.1 | Soft size, prob. τ 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP, 200 epochs | best (lowest validation loss) | 10 | 0.416 | 0.263 | 0.803 | 0.275 | 0.793 | 4.98 | 0.400 | 0.660 | 0.766 | 0.868 | 0.295 | 0.496 | 0.503 |
| per-step MLP, 200 epochs | highest validation top-1 | 17 | 0.423 | 0.285 | 0.804 | 0.277 | 0.799 | 5.06 | 0.397 | 0.650 | 0.773 | 0.882 | 0.294 | 0.500 | 0.503 |
| per-step MLP, 200 epochs | best by validation set size at α | 15 | 0.415 | 0.254 | 0.800 | 0.270 | 0.786 | 4.91 | 0.405 | 0.659 | 0.766 | 0.872 | 0.288 | 0.494 | 0.502 |
| per-step MLP, 200 epochs | last | 200 | 0.382 | 0.337 | 0.803 | 0.347 | 0.811 | 6.48 | 0.374 | 0.613 | 0.740 | 0.844 | 0.348 | 0.551 | 0.512 |
| 1-layer Transformer, 200 epochs | best (lowest validation loss) | 7 | 0.410 | 0.270 | 0.806 | 0.255 | 0.786 | 4.63 | 0.407 | 0.683 | 0.780 | 0.882 | 0.280 | 0.494 | 0.503 |
| 1-layer Transformer, 200 epochs | highest validation top-1 | 20 | 0.434 | 0.289 | 0.804 | 0.291 | 0.811 | 5.35 | 0.408 | 0.641 | 0.765 | 0.873 | 0.301 | 0.526 | 0.507 |
| 1-layer Transformer, 200 epochs | best by validation set size at α | 18 | 0.425 | 0.253 | 0.785 | 0.274 | 0.799 | 5.02 | 0.420 | 0.676 | 0.791 | 0.876 | 0.288 | 0.521 | 0.507 |
| 1-layer Transformer, 200 epochs | last | 200 | 0.407 | 0.293 | 0.795 | 0.323 | 0.800 | 6.04 | 0.390 | 0.629 | 0.762 | 0.851 | 0.327 | 0.550 | 0.513 |
| per-step MLP, 1,000 epochs | best (lowest validation loss) | 10 | 0.416 | 0.263 | 0.803 | 0.275 | 0.793 | 4.98 | 0.400 | 0.660 | 0.766 | 0.868 | 0.295 | 0.496 | 0.503 |
| per-step MLP, 1,000 epochs | highest validation top-1 | 17 | 0.423 | 0.285 | 0.804 | 0.277 | 0.799 | 5.06 | 0.397 | 0.650 | 0.773 | 0.882 | 0.294 | 0.500 | 0.503 |
| per-step MLP, 1,000 epochs | best by validation set size at α | 15 | 0.415 | 0.254 | 0.800 | 0.270 | 0.786 | 4.91 | 0.405 | 0.659 | 0.766 | 0.872 | 0.288 | 0.494 | 0.502 |
| per-step MLP, 1,000 epochs | last | 1000 | 0.337 | 0.338 | 0.807 | 0.364 | 0.802 | 6.82 | 0.357 | 0.604 | 0.728 | 0.849 | 0.366 | 0.549 | 0.513 |
| 1-layer Transformer, 1,000 epochs | best (lowest validation loss) | 7 | 0.410 | 0.270 | 0.806 | 0.255 | 0.786 | 4.63 | 0.407 | 0.683 | 0.780 | 0.882 | 0.280 | 0.494 | 0.503 |
| 1-layer Transformer, 1,000 epochs | highest validation top-1 | 20 | 0.434 | 0.289 | 0.804 | 0.291 | 0.811 | 5.35 | 0.408 | 0.641 | 0.765 | 0.873 | 0.301 | 0.526 | 0.507 |
| 1-layer Transformer, 1,000 epochs | best by validation set size at α | 18 | 0.425 | 0.253 | 0.785 | 0.274 | 0.799 | 5.02 | 0.420 | 0.676 | 0.791 | 0.876 | 0.288 | 0.521 | 0.507 |
| 1-layer Transformer, 1,000 epochs | last | 1000 | 0.375 | 0.297 | 0.795 | 0.316 | 0.811 | 5.90 | 0.387 | 0.651 | 0.769 | 0.874 | 0.319 | 0.548 | 0.513 |
| per-step MLP, 500 epochs | best (lowest validation loss) | 10 | 0.416 | 0.263 | 0.803 | 0.275 | 0.793 | 4.98 | 0.400 | 0.660 | 0.766 | 0.868 | 0.295 | 0.496 | 0.503 |
| per-step MLP, 500 epochs | highest validation top-1 | 17 | 0.423 | 0.285 | 0.804 | 0.277 | 0.799 | 5.06 | 0.397 | 0.650 | 0.773 | 0.882 | 0.294 | 0.500 | 0.503 |
| per-step MLP, 500 epochs | best by validation set size at α | 15 | 0.415 | 0.254 | 0.800 | 0.270 | 0.786 | 4.91 | 0.405 | 0.659 | 0.766 | 0.872 | 0.288 | 0.494 | 0.502 |
| per-step MLP, 500 epochs | last | 500 | 0.357 | 0.354 | 0.804 | 0.360 | 0.809 | 6.75 | 0.375 | 0.609 | 0.731 | 0.845 | 0.360 | 0.549 | 0.513 |
| 1-layer Transformer, 500 epochs | best (lowest validation loss) | 7 | 0.410 | 0.270 | 0.806 | 0.255 | 0.786 | 4.63 | 0.407 | 0.683 | 0.780 | 0.882 | 0.280 | 0.494 | 0.503 |
| 1-layer Transformer, 500 epochs | highest validation top-1 | 20 | 0.434 | 0.289 | 0.804 | 0.291 | 0.811 | 5.35 | 0.408 | 0.641 | 0.765 | 0.873 | 0.301 | 0.526 | 0.507 |
| 1-layer Transformer, 500 epochs | best by validation set size at α | 18 | 0.425 | 0.253 | 0.785 | 0.274 | 0.799 | 5.02 | 0.420 | 0.676 | 0.791 | 0.876 | 0.288 | 0.521 | 0.507 |
| 1-layer Transformer, 500 epochs | last | 500 | 0.386 | 0.318 | 0.804 | 0.329 | 0.812 | 6.14 | 0.368 | 0.636 | 0.762 | 0.861 | 0.332 | 0.549 | 0.513 |

## Checkpoints, qwen3_5_9b

- per-step MLP, 200 epochs: last `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_mlp/sweep/qwen3_5_9b.last.pt`; best (lowest validation loss) `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_mlp/sweep/qwen3_5_9b.best_val_loss.pt`; highest validation top-1 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_mlp/sweep/qwen3_5_9b.best_top1.pt`; best by validation set size at α = 0.05 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_mlp/sweep/qwen3_5_9b.best_a0.05.pt`; best by validation set size at α = 0.1 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_mlp/sweep/qwen3_5_9b.best_a0.1.pt`; best by validation set size at α = 0.2 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_mlp/sweep/qwen3_5_9b.best_a0.2.pt`
- 1-layer Transformer, 200 epochs: last `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_transformer/sweep/qwen3_5_9b.last.pt`; best (lowest validation loss) `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_transformer/sweep/qwen3_5_9b.best_val_loss.pt`; highest validation top-1 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_transformer/sweep/qwen3_5_9b.best_top1.pt`; best by validation set size at α = 0.05 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_transformer/sweep/qwen3_5_9b.best_a0.05.pt`; best by validation set size at α = 0.1 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_transformer/sweep/qwen3_5_9b.best_a0.1.pt`; best by validation set size at α = 0.2 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_transformer/sweep/qwen3_5_9b.best_a0.2.pt`
- per-step MLP, 1,000 epochs: last `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_mlp_1000/sweep/qwen3_5_9b.last.pt`; best (lowest validation loss) `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_mlp_1000/sweep/qwen3_5_9b.best_val_loss.pt`; highest validation top-1 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_mlp_1000/sweep/qwen3_5_9b.best_top1.pt`; best by validation set size at α = 0.05 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_mlp_1000/sweep/qwen3_5_9b.best_a0.05.pt`; best by validation set size at α = 0.1 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_mlp_1000/sweep/qwen3_5_9b.best_a0.1.pt`; best by validation set size at α = 0.2 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_mlp_1000/sweep/qwen3_5_9b.best_a0.2.pt`
- 1-layer Transformer, 1,000 epochs: last `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_transformer_1000/sweep/qwen3_5_9b.last.pt`; best (lowest validation loss) `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_transformer_1000/sweep/qwen3_5_9b.best_val_loss.pt`; highest validation top-1 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_transformer_1000/sweep/qwen3_5_9b.best_top1.pt`; best by validation set size at α = 0.05 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_transformer_1000/sweep/qwen3_5_9b.best_a0.05.pt`; best by validation set size at α = 0.1 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_transformer_1000/sweep/qwen3_5_9b.best_a0.1.pt`; best by validation set size at α = 0.2 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_transformer_1000/sweep/qwen3_5_9b.best_a0.2.pt`
- per-step MLP, 500 epochs: last `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_mlp_500/sweep/qwen3_5_9b.last.pt`; best (lowest validation loss) `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_mlp_500/sweep/qwen3_5_9b.best_val_loss.pt`; highest validation top-1 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_mlp_500/sweep/qwen3_5_9b.best_top1.pt`; best by validation set size at α = 0.05 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_mlp_500/sweep/qwen3_5_9b.best_a0.05.pt`; best by validation set size at α = 0.1 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_mlp_500/sweep/qwen3_5_9b.best_a0.1.pt`; best by validation set size at α = 0.2 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_mlp_500/sweep/qwen3_5_9b.best_a0.2.pt`
- 1-layer Transformer, 500 epochs: last `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_transformer_500/sweep/qwen3_5_9b.last.pt`; best (lowest validation loss) `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_transformer_500/sweep/qwen3_5_9b.best_val_loss.pt`; highest validation top-1 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_transformer_500/sweep/qwen3_5_9b.best_top1.pt`; best by validation set size at α = 0.05 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_transformer_500/sweep/qwen3_5_9b.best_a0.05.pt`; best by validation set size at α = 0.1 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_transformer_500/sweep/qwen3_5_9b.best_a0.1.pt`; best by validation set size at α = 0.2 `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_transformer_500/sweep/qwen3_5_9b.best_a0.2.pt`

## Figures

- `plots/training_curves.png`
- `plots/step_losses.png`
- `plots/best_vs_last.png`
