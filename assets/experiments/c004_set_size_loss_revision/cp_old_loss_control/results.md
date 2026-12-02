The campaign's bar on the difference in test relative set size to the cross-entropy reference at the same α is 0.02; every arm has 1 seed (± is the standard deviation over seeds, left out when it is zero).

## α = 0.05, target coverage 0.95, qwen3_5_9b

Test split, calibrated on the calibration split at this α; the difference is test relative set size minus the reference's (negative = smaller sets). Top-k is the share of traces whose true step is among the k highest-scored steps; the soft sizes are at the calibrated threshold.

| Arm | Selected | Test coverage | Test rel. size | Difference to reference | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, old loss (τ 0.05) | Soft size, log-probability (τ 0.5) | External (recal.) coverage | External rel. size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference: cross-entropy, all training data |  | 0.943 ± 0.006 | 0.586 ± 0.023 | 0 (difference taken against this row) | 10.83 ± 0.43 | 0.381 ± 0.010 | 0.644 | 0.770 | 0.869 | 0.608 | 0.587 | 0.952 ± 0.001 | 0.539 ± 0.015 |
| old loss on 1 − π, learned threshold |  | 0.951 | 0.616 | +0.030 | 11.46 | 0.389 | 0.633 | 0.750 | 0.859 | 0.608 | 0.609 | 0.950 | 0.584 |
| old loss on 1 − π, in-batch quantile |  | 0.940 | 0.578 | -0.007 | 10.67 | 0.379 | 0.636 | 0.754 | 0.858 | 0.598 | 0.566 | 0.952 | 0.564 |

Threshold at the selected epoch of each final seed (evaluation discards it and recalibrates):

| Arm | Seed | Selected epoch | Training threshold | Exact quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- | --- |
| old loss on 1 − π, learned threshold | 0 | 13 | 0.990 | 0.985 | 0.005 |
| old loss on 1 − π, in-batch quantile | 0 | 11 | 0.985 | 0.983 | 0.002 |

Best validation relative set size at this α per swept value, over the other settings:

- **old loss on 1 − π, learned threshold**: no grid, one run
- **old loss on 1 − π, in-batch quantile**: no grid, one run

## α = 0.1, target coverage 0.9, qwen3_5_9b

Test split, calibrated on the calibration split at this α; the difference is test relative set size minus the reference's (negative = smaller sets). Top-k is the share of traces whose true step is among the k highest-scored steps; the soft sizes are at the calibrated threshold.

| Arm | Selected | Test coverage | Test rel. size | Difference to reference | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, old loss (τ 0.05) | Soft size, log-probability (τ 0.5) | External (recal.) coverage | External rel. size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference: cross-entropy, all training data |  | 0.900 ± 0.006 | 0.452 ± 0.006 | 0 (difference taken against this row) | 8.31 ± 0.12 | 0.381 ± 0.010 | 0.644 | 0.770 | 0.869 | 0.575 | 0.459 | 0.904 ± 0.000 | 0.411 ± 0.008 |
| old loss on 1 − π, learned threshold |  | 0.895 | 0.471 | +0.019 | 8.68 | 0.398 | 0.640 | 0.765 | 0.864 | 0.578 | 0.473 | 0.903 | 0.405 |
| old loss on 1 − π, in-batch quantile |  | 0.891 | 0.463 | +0.011 | 8.47 | 0.366 | 0.656 | 0.767 | 0.860 | 0.566 | 0.465 | 0.903 | 0.428 |

Threshold at the selected epoch of each final seed (evaluation discards it and recalibrates):

| Arm | Seed | Selected epoch | Training threshold | Exact quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- | --- |
| old loss on 1 − π, learned threshold | 0 | 9 | 0.977 | 0.973 | 0.004 |
| old loss on 1 − π, in-batch quantile | 0 | 12 | 0.972 | 0.972 | -0.000 |

Best validation relative set size at this α per swept value, over the other settings:

- **old loss on 1 − π, learned threshold**: no grid, one run
- **old loss on 1 − π, in-batch quantile**: no grid, one run

## α = 0.2, target coverage 0.8, qwen3_5_9b

Test split, calibrated on the calibration split at this α; the difference is test relative set size minus the reference's (negative = smaller sets). Top-k is the share of traces whose true step is among the k highest-scored steps; the soft sizes are at the calibrated threshold.

| Arm | Selected | Test coverage | Test rel. size | Difference to reference | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, old loss (τ 0.05) | Soft size, log-probability (τ 0.5) | External (recal.) coverage | External rel. size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference: cross-entropy, all training data |  | 0.808 ± 0.008 | 0.307 ± 0.004 | 0 (difference taken against this row) | 5.58 ± 0.07 | 0.381 ± 0.010 | 0.644 | 0.770 | 0.869 | 0.497 | 0.319 | 0.807 ± 0.002 | 0.270 ± 0.004 |
| old loss on 1 − π, learned threshold |  | 0.788 | 0.298 | -0.008 | 5.43 | 0.384 | 0.649 | 0.761 | 0.864 | 0.489 | 0.320 | 0.805 | 0.277 |
| old loss on 1 − π, in-batch quantile |  | 0.792 | 0.311 | +0.005 | 5.66 | 0.369 | 0.641 | 0.762 | 0.855 | 0.474 | 0.324 | 0.806 | 0.275 |

Threshold at the selected epoch of each final seed (evaluation discards it and recalibrates):

| Arm | Seed | Selected epoch | Training threshold | Exact quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- | --- |
| old loss on 1 − π, learned threshold | 0 | 6 | 0.955 | 0.946 | 0.009 |
| old loss on 1 − π, in-batch quantile | 0 | 18 | 0.939 | 0.938 | 0.000 |

Best validation relative set size at this α per swept value, over the other settings:

- **old loss on 1 − π, learned threshold**: no grid, one run
- **old loss on 1 − π, in-batch quantile**: no grid, one run
