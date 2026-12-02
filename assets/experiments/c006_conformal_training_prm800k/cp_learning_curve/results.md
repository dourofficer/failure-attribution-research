# cp_learning_curve

Cross-entropy from scratch for 500 epochs on nested subsets of the 5,042 training problems (26,152 traces): 10%, 20%, 40%, 80% of the problems, each the first k problems of one fixed permutation (seed 0) with all their traces, so a smaller subset lies inside every larger one and no problem is split. Each subset has its own standardisation statistics. Seed 0; validation, calibration and test splits unchanged. Epochs count from 1.

**Selection.** *Best* is the epoch with the lowest validation cross-entropy (ties: the earliest), one checkpoint per run, the same at every α; its sets are still calibrated at each α. Secondary columns: *highest val. top-1* (ties: the earliest) and *best by val. set size*, the epoch with the lowest calibrated relative set size on validation at the table's α (two fixed halves of the validation split). *Last* is the final epoch. Test: calibrated on the calibration split at the table's α, evaluated on the test split. Top-k: share of test traces whose true step is among the k highest-scored steps, at that checkpoint.

*95% interval* of test coverage: percentile interval over 1,000 bootstrap resamples of the test problems (seed 0; all traces of a drawn problem are kept); the calibrated threshold is held fixed, so the interval is the spread due to the test problems only.

A smaller subset gets fewer optimiser steps per epoch (batch 256), so the same 500 epochs are fewer updates; the convergence table gives the steps per epoch.

The 100% rows are read from `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/results.json` (cp_ce_converged, all training traces).

## Recipe, qwen3_5_9b

| Scorer | Peak learning rate | Schedule | Weight decay | Input dropout | Epochs | Same recipe as the 100% point |
| --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 0.0001 | step (×0.1 after epochs 250, 375) | 0.1 | 0.3 | 500 | yes |
| 1-layer Transformer | 0.0001 | step (×0.1 after epochs 250, 375) | 0.1 | 0.3 | 500 | yes |
| linear probe | 0.0001 | step (×0.1 after epochs 250, 375) | 0.1 | 0.3 | 500 | yes |

## α = 0.05, target coverage 0.95, qwen3_5_9b

| Scorer | Training problems | Training traces | Best epoch (lowest val. loss) | Test rel. size, best | Test rel. size, last | Test rel. size, highest val. top-1 (epoch) | Test rel. size, best by val. set size (epoch) | Test coverage, best (95% interval) | Test coverage, last (95% interval) | Top-1 / 3 / 5 / 8, best | Top-1 / 3 / 5 / 8, last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 504 (10%) | 2,647 | 16 | 0.628 | 0.718 | 0.628 (16) | 0.630 (19) | 0.950 (0.944–0.956) | 0.956 (0.950–0.962) | 0.401 / 0.678 / 0.811 / 0.907 | 0.337 / 0.622 / 0.765 / 0.881 |
| per-step MLP | 1,008 (20%) | 5,257 | 12 | 0.587 | 0.719 | 0.585 (14) | 0.588 (23) | 0.950 (0.944–0.956) | 0.950 (0.943–0.956) | 0.412 / 0.695 / 0.820 / 0.917 | 0.346 / 0.623 / 0.761 / 0.879 |
| per-step MLP | 2,017 (40%) | 10,532 | 15 | 0.553 | 0.694 | 0.563 (25) | 0.556 (16) | 0.946 (0.940–0.952) | 0.958 (0.952–0.963) | 0.424 / 0.706 / 0.831 / 0.922 | 0.363 / 0.636 / 0.780 / 0.892 |
| per-step MLP | 4,034 (80%) | 20,792 | 16 | 0.553 | 0.656 | 0.554 (22) | 0.548 (27) | 0.953 (0.947–0.959) | 0.954 (0.948–0.959) | 0.430 / 0.712 / 0.842 / 0.927 | 0.372 / 0.653 / 0.788 / 0.897 |
| per-step MLP | 5,042 (100%) (cp_ce_converged) | 26,152 | 14 | 0.537 | 0.633 | 0.537 (14) | 0.539 (28) | 0.948 (0.942–0.954) | 0.951 (0.945–0.957) | 0.439 / 0.715 / 0.842 / 0.926 | 0.375 / 0.665 / 0.800 / 0.905 |
| 1-layer Transformer | 504 (10%) | 2,647 | 11 | 0.601 | 0.764 | 0.613 (17) | 0.601 (11) | 0.950 (0.943–0.956) | 0.954 (0.948–0.960) | 0.380 / 0.673 / 0.801 / 0.906 | 0.329 / 0.603 / 0.741 / 0.858 |
| 1-layer Transformer | 1,008 (20%) | 5,257 | 12 | 0.574 | 0.712 | 0.581 (13) | 0.581 (29) | 0.950 (0.944–0.956) | 0.950 (0.944–0.957) | 0.407 / 0.692 / 0.818 / 0.914 | 0.356 / 0.619 / 0.760 / 0.869 |
| 1-layer Transformer | 2,017 (40%) | 10,532 | 15 | 0.542 | 0.664 | 0.555 (25) | 0.552 (31) | 0.946 (0.940–0.952) | 0.952 (0.946–0.958) | 0.430 / 0.706 / 0.835 / 0.924 | 0.375 / 0.648 / 0.781 / 0.889 |
| 1-layer Transformer | 4,034 (80%) | 20,792 | 21 | 0.532 | 0.623 | 0.531 (33) | 0.532 (24) | 0.952 (0.947–0.958) | 0.951 (0.946–0.957) | 0.430 / 0.721 / 0.847 / 0.930 | 0.390 / 0.662 / 0.797 / 0.899 |
| 1-layer Transformer | 5,042 (100%) (cp_ce_converged) | 26,152 | 17 | 0.523 | 0.597 | 0.528 (22) | 0.521 (13) | 0.950 (0.944–0.956) | 0.948 (0.941–0.954) | 0.439 / 0.721 / 0.846 / 0.928 | 0.397 / 0.669 / 0.802 / 0.902 |
| linear probe | 504 (10%) | 2,647 | 84 | 0.603 | 0.616 | 0.607 (86) | 0.606 (148) | 0.946 (0.939–0.952) | 0.950 (0.943–0.955) | 0.381 / 0.673 / 0.802 / 0.908 | 0.378 / 0.664 / 0.798 / 0.903 |
| linear probe | 1,008 (20%) | 5,257 | 206 | 0.598 | 0.600 | 0.597 (107) | 0.602 (192) | 0.951 (0.945–0.957) | 0.952 (0.945–0.958) | 0.398 / 0.682 / 0.818 / 0.914 | 0.397 / 0.681 / 0.816 / 0.913 |
| linear probe | 2,017 (40%) | 10,532 | 136 | 0.571 | 0.571 | 0.561 (170) | 0.573 (231) | 0.951 (0.944–0.957) | 0.951 (0.944–0.956) | 0.407 / 0.698 / 0.821 / 0.920 | 0.409 / 0.700 / 0.824 / 0.920 |
| linear probe | 4,034 (80%) | 20,792 | 221 | 0.558 | 0.557 | 0.558 (138) | 0.555 (139) | 0.949 (0.943–0.955) | 0.949 (0.942–0.955) | 0.419 / 0.705 / 0.830 / 0.924 | 0.418 / 0.703 / 0.830 / 0.924 |
| linear probe | 5,042 (100%) (cp_ce_converged) | 26,152 | 88 | 0.557 | 0.558 | 0.560 (202) | 0.561 (105) | 0.949 (0.943–0.955) | 0.949 (0.943–0.955) | 0.419 / 0.704 / 0.829 / 0.926 | 0.417 / 0.706 / 0.830 / 0.924 |

## α = 0.1, target coverage 0.9, qwen3_5_9b

| Scorer | Training problems | Training traces | Best epoch (lowest val. loss) | Test rel. size, best | Test rel. size, last | Test rel. size, highest val. top-1 (epoch) | Test rel. size, best by val. set size (epoch) | Test coverage, best (95% interval) | Test coverage, last (95% interval) | Top-1 / 3 / 5 / 8, best | Top-1 / 3 / 5 / 8, last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 504 (10%) | 2,647 | 16 | 0.463 | 0.568 | 0.463 (16) | 0.463 (16) | 0.903 (0.894–0.911) | 0.904 (0.895–0.912) | 0.401 / 0.678 / 0.811 / 0.907 | 0.337 / 0.622 / 0.765 / 0.881 |
| per-step MLP | 1,008 (20%) | 5,257 | 12 | 0.446 | 0.571 | 0.440 (14) | 0.445 (23) | 0.906 (0.898–0.914) | 0.899 (0.890–0.907) | 0.412 / 0.695 / 0.820 / 0.917 | 0.346 / 0.623 / 0.761 / 0.879 |
| per-step MLP | 2,017 (40%) | 10,532 | 15 | 0.411 | 0.542 | 0.416 (25) | 0.407 (16) | 0.902 (0.893–0.912) | 0.902 (0.894–0.911) | 0.424 / 0.706 / 0.831 / 0.922 | 0.363 / 0.636 / 0.780 / 0.892 |
| per-step MLP | 4,034 (80%) | 20,792 | 16 | 0.395 | 0.487 | 0.398 (22) | 0.407 (44) | 0.900 (0.892–0.909) | 0.901 (0.893–0.909) | 0.430 / 0.712 / 0.842 / 0.927 | 0.372 / 0.653 / 0.788 / 0.897 |
| per-step MLP | 5,042 (100%) (cp_ce_converged) | 26,152 | 14 | 0.394 | 0.482 | 0.394 (14) | 0.393 (30) | 0.900 (0.892–0.909) | 0.905 (0.897–0.914) | 0.439 / 0.715 / 0.842 / 0.926 | 0.375 / 0.665 / 0.800 / 0.905 |
| 1-layer Transformer | 504 (10%) | 2,647 | 11 | 0.457 | 0.631 | 0.456 (17) | 0.462 (16) | 0.901 (0.892–0.910) | 0.901 (0.892–0.909) | 0.380 / 0.673 / 0.801 / 0.906 | 0.329 / 0.603 / 0.741 / 0.858 |
| 1-layer Transformer | 1,008 (20%) | 5,257 | 12 | 0.433 | 0.573 | 0.436 (13) | 0.428 (24) | 0.901 (0.893–0.910) | 0.902 (0.893–0.910) | 0.407 / 0.692 / 0.818 / 0.914 | 0.356 / 0.619 / 0.760 / 0.869 |
| 1-layer Transformer | 2,017 (40%) | 10,532 | 15 | 0.413 | 0.509 | 0.413 (25) | 0.408 (19) | 0.905 (0.896–0.913) | 0.900 (0.892–0.908) | 0.430 / 0.706 / 0.835 / 0.924 | 0.375 / 0.648 / 0.781 / 0.889 |
| 1-layer Transformer | 4,034 (80%) | 20,792 | 21 | 0.389 | 0.478 | 0.382 (33) | 0.390 (19) | 0.903 (0.895–0.912) | 0.904 (0.896–0.912) | 0.430 / 0.721 / 0.847 / 0.930 | 0.390 / 0.662 / 0.797 / 0.899 |
| 1-layer Transformer | 5,042 (100%) (cp_ce_converged) | 26,152 | 17 | 0.381 | 0.451 | 0.377 (22) | 0.392 (14) | 0.898 (0.889–0.907) | 0.896 (0.887–0.905) | 0.439 / 0.721 / 0.846 / 0.928 | 0.397 / 0.669 / 0.802 / 0.902 |
| linear probe | 504 (10%) | 2,647 | 84 | 0.475 | 0.481 | 0.471 (86) | 0.471 (116) | 0.903 (0.894–0.912) | 0.902 (0.894–0.910) | 0.381 / 0.673 / 0.802 / 0.908 | 0.378 / 0.664 / 0.798 / 0.903 |
| linear probe | 1,008 (20%) | 5,257 | 206 | 0.456 | 0.455 | 0.453 (107) | 0.457 (170) | 0.903 (0.893–0.911) | 0.903 (0.894–0.911) | 0.398 / 0.682 / 0.818 / 0.914 | 0.397 / 0.681 / 0.816 / 0.913 |
| linear probe | 2,017 (40%) | 10,532 | 136 | 0.436 | 0.435 | 0.438 (170) | 0.437 (238) | 0.904 (0.895–0.913) | 0.906 (0.896–0.914) | 0.407 / 0.698 / 0.821 / 0.920 | 0.409 / 0.700 / 0.824 / 0.920 |
| linear probe | 4,034 (80%) | 20,792 | 221 | 0.430 | 0.430 | 0.432 (138) | 0.429 (132) | 0.905 (0.897–0.914) | 0.906 (0.897–0.914) | 0.419 / 0.705 / 0.830 / 0.924 | 0.418 / 0.703 / 0.830 / 0.924 |
| linear probe | 5,042 (100%) (cp_ce_converged) | 26,152 | 88 | 0.429 | 0.429 | 0.428 (202) | 0.425 (55) | 0.907 (0.899–0.916) | 0.906 (0.897–0.914) | 0.419 / 0.704 / 0.829 / 0.926 | 0.417 / 0.706 / 0.830 / 0.924 |

## α = 0.2, target coverage 0.8, qwen3_5_9b

| Scorer | Training problems | Training traces | Best epoch (lowest val. loss) | Test rel. size, best | Test rel. size, last | Test rel. size, highest val. top-1 (epoch) | Test rel. size, best by val. set size (epoch) | Test coverage, best (95% interval) | Test coverage, last (95% interval) | Top-1 / 3 / 5 / 8, best | Top-1 / 3 / 5 / 8, last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 504 (10%) | 2,647 | 16 | 0.298 | 0.386 | 0.298 (16) | 0.296 (20) | 0.803 (0.791–0.815) | 0.804 (0.792–0.815) | 0.401 / 0.678 / 0.811 / 0.907 | 0.337 / 0.622 / 0.765 / 0.881 |
| per-step MLP | 1,008 (20%) | 5,257 | 12 | 0.285 | 0.385 | 0.279 (14) | 0.285 (12) | 0.807 (0.795–0.818) | 0.804 (0.792–0.815) | 0.412 / 0.695 / 0.820 / 0.917 | 0.346 / 0.623 / 0.761 / 0.879 |
| per-step MLP | 2,017 (40%) | 10,532 | 15 | 0.268 | 0.352 | 0.270 (25) | 0.268 (15) | 0.807 (0.795–0.818) | 0.792 (0.781–0.804) | 0.424 / 0.706 / 0.831 / 0.922 | 0.363 / 0.636 / 0.780 / 0.892 |
| per-step MLP | 4,034 (80%) | 20,792 | 16 | 0.255 | 0.321 | 0.251 (22) | 0.253 (41) | 0.804 (0.792–0.816) | 0.794 (0.783–0.806) | 0.430 / 0.712 / 0.842 / 0.927 | 0.372 / 0.653 / 0.788 / 0.897 |
| per-step MLP | 5,042 (100%) (cp_ce_converged) | 26,152 | 14 | 0.250 | 0.317 | 0.250 (14) | 0.249 (24) | 0.801 (0.790–0.813) | 0.799 (0.787–0.812) | 0.439 / 0.715 / 0.842 / 0.926 | 0.375 / 0.665 / 0.800 / 0.905 |
| 1-layer Transformer | 504 (10%) | 2,647 | 11 | 0.299 | 0.452 | 0.303 (17) | 0.301 (22) | 0.798 (0.786–0.810) | 0.802 (0.790–0.812) | 0.380 / 0.673 / 0.801 / 0.906 | 0.329 / 0.603 / 0.741 / 0.858 |
| 1-layer Transformer | 1,008 (20%) | 5,257 | 12 | 0.282 | 0.383 | 0.280 (13) | 0.277 (30) | 0.805 (0.794–0.817) | 0.797 (0.786–0.809) | 0.407 / 0.692 / 0.818 / 0.914 | 0.356 / 0.619 / 0.760 / 0.869 |
| 1-layer Transformer | 2,017 (40%) | 10,532 | 15 | 0.261 | 0.333 | 0.260 (25) | 0.263 (26) | 0.802 (0.790–0.814) | 0.799 (0.788–0.810) | 0.430 / 0.706 / 0.835 / 0.924 | 0.375 / 0.648 / 0.781 / 0.889 |
| 1-layer Transformer | 4,034 (80%) | 20,792 | 21 | 0.249 | 0.311 | 0.250 (33) | 0.246 (32) | 0.806 (0.795–0.817) | 0.805 (0.792–0.815) | 0.430 / 0.721 / 0.847 / 0.930 | 0.390 / 0.662 / 0.797 / 0.899 |
| 1-layer Transformer | 5,042 (100%) (cp_ce_converged) | 26,152 | 17 | 0.245 | 0.295 | 0.245 (22) | 0.243 (27) | 0.803 (0.792–0.815) | 0.805 (0.793–0.817) | 0.439 / 0.721 / 0.846 / 0.928 | 0.397 / 0.669 / 0.802 / 0.902 |
| linear probe | 504 (10%) | 2,647 | 84 | 0.315 | 0.315 | 0.315 (86) | 0.314 (142) | 0.804 (0.793–0.817) | 0.803 (0.790–0.815) | 0.381 / 0.673 / 0.802 / 0.908 | 0.378 / 0.664 / 0.798 / 0.903 |
| linear probe | 1,008 (20%) | 5,257 | 206 | 0.294 | 0.296 | 0.294 (107) | 0.297 (84) | 0.809 (0.797–0.821) | 0.811 (0.800–0.822) | 0.398 / 0.682 / 0.818 / 0.914 | 0.397 / 0.681 / 0.816 / 0.913 |
| linear probe | 2,017 (40%) | 10,532 | 136 | 0.284 | 0.281 | 0.283 (170) | 0.282 (146) | 0.806 (0.794–0.818) | 0.802 (0.789–0.813) | 0.407 / 0.698 / 0.821 / 0.920 | 0.409 / 0.700 / 0.824 / 0.920 |
| linear probe | 4,034 (80%) | 20,792 | 221 | 0.273 | 0.276 | 0.276 (138) | 0.275 (93) | 0.803 (0.791–0.815) | 0.806 (0.794–0.819) | 0.419 / 0.705 / 0.830 / 0.924 | 0.418 / 0.703 / 0.830 / 0.924 |
| linear probe | 5,042 (100%) (cp_ce_converged) | 26,152 | 88 | 0.273 | 0.276 | 0.277 (202) | 0.276 (250) | 0.805 (0.793–0.817) | 0.809 (0.797–0.821) | 0.419 / 0.704 / 0.829 / 0.926 | 0.417 / 0.706 / 0.830 / 0.924 |

## Convergence of the training classification loss and selected epochs, qwen3_5_9b

Relative change: |mean of the last 10% of epochs − mean of the 10% before| / earlier mean; absolute change: the signed difference; the 1% rule is on the relative change.

| Scorer | Training problems | Training traces | Epochs | Steps per epoch | first N | stays from N | rel. change, last 10% | abs. change, last 10% | converged (1% rule) | Best epoch (lowest val. loss) | Highest val. top-1 epoch | Best epoch by val. set size, α = 0.05 | Best epoch by val. set size, α = 0.1 | Best epoch by val. set size, α = 0.2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 504 | 2,647 | 500 | 11 | 21 | never | 2.08% | -0.0040 | **no** | 16 | 16 | 19 | 16 | 20 |
| per-step MLP | 1,008 | 5,257 | 500 | 21 | 21 | never | 2.01% | -0.0047 | **no** | 12 | 14 | 23 | 23 | 12 |
| per-step MLP | 2,017 | 10,532 | 500 | 42 | 10 | never | 1.10% | -0.0049 | **no** | 15 | 25 | 16 | 16 | 15 |
| per-step MLP | 4,034 | 20,792 | 500 | 82 | 10 | 438 | 0.20% | -0.0014 | yes | 16 | 22 | 27 | 44 | 41 |
| 1-layer Transformer | 504 | 2,647 | 500 | 11 | 12 | never | 2.88% | -0.0020 | **no** | 11 | 17 | 11 | 16 | 22 |
| 1-layer Transformer | 1,008 | 5,257 | 500 | 21 | 12 | never | 1.55% | +0.0020 | **no** | 12 | 13 | 29 | 24 | 30 |
| 1-layer Transformer | 2,017 | 10,532 | 500 | 42 | 10 | 457 | 0.26% | +0.0007 | yes | 15 | 25 | 31 | 19 | 26 |
| 1-layer Transformer | 4,034 | 20,792 | 500 | 82 | 10 | 457 | 0.04% | -0.0002 | yes | 21 | 33 | 24 | 19 | 32 |
| linear probe | 504 | 2,647 | 500 | 11 | 12 | 147 | 0.01% | -0.0002 | yes | 84 | 86 | 148 | 116 | 142 |
| linear probe | 1,008 | 5,257 | 500 | 21 | 11 | 30 | 0.09% | +0.0016 | yes | 206 | 107 | 192 | 170 | 84 |
| linear probe | 2,017 | 10,532 | 500 | 42 | 10 | 19 | 0.03% | -0.0005 | yes | 136 | 170 | 231 | 238 | 146 |
| linear probe | 4,034 | 20,792 | 500 | 82 | 10 | 10 | 0.02% | -0.0003 | yes | 221 | 138 | 139 | 132 | 93 |

## Figures

- `plots/learning_curve.png`
- `plots/training_curves_logx.png`
- `plots/training_curves_linx.png`
