The campaign's bar on the difference in test relative set size to the cross-entropy reference at the same α is 0.02; every arm has 1 seed (± is the standard deviation over seeds, left out when it is zero).

## α = 0.05, target coverage 0.95, qwen3_5_9b

Test split, calibrated on the calibration split at this α; the difference is test relative set size minus the reference's (negative = smaller sets). Top-k is the share of traces whose true step is among the k highest-scored steps; the soft sizes are at the calibrated threshold.

| Arm | Selected | Test coverage | Test rel. size | Difference to reference | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, old loss (τ 0.05) | Soft size, log-probability (τ 0.5) | External (recal.) coverage | External rel. size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference: cross-entropy, all training data |  | 0.943 ± 0.006 | 0.586 ± 0.023 | 0 (difference taken against this row) | 10.83 ± 0.43 | 0.381 ± 0.010 | 0.651 ± 0.005 | 0.766 ± 0.003 | 0.871 ± 0.002 | 0.606 ± 0.006 | 0.578 ± 0.022 | 0.952 ± 0.001 | 0.539 ± 0.015 |
| log-probability set-size loss, learned threshold | lam 1, tau 1 | 0.951 | 0.614 | +0.029 | 11.55 | 0.378 | 0.635 | 0.755 | 0.862 | 0.619 | 0.613 | 0.952 | 0.519 |
| log-probability set-size loss, in-batch quantile | lam 0.3, tau 0.25 | 0.948 | 0.604 | +0.018 | 11.20 | 0.382 | 0.650 | 0.758 | 0.863 | 0.609 | 0.591 | 0.952 | 0.542 |

Threshold at the selected epoch of each final seed (evaluation discards it and recalibrates):

| Arm | Seed | Selected epoch | Training threshold | Exact quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- | --- |
| log-probability set-size loss, learned threshold | 0 | 9 | 0.995 | 0.992 | 0.003 |
| log-probability set-size loss, in-batch quantile | 0 | 13 | 0.985 | 0.984 | 0.001 |

Best validation relative set size at this α per swept value, over the other settings:

- **log-probability set-size loss, learned threshold** (9 runs): lam: 1 → 0.587, 0.3 → 0.587, 0.1 → 0.587; tau: 1 → 0.587, 0.5 → 0.587, 0.25 → 0.589
- **log-probability set-size loss, in-batch quantile** (9 runs): lam: 0.3 → 0.598, 0.1 → 0.601, 0.03 → 0.606; tau: 0.25 → 0.598, 1 → 0.601, 0.5 → 0.607

## α = 0.1, target coverage 0.9, qwen3_5_9b

Test split, calibrated on the calibration split at this α; the difference is test relative set size minus the reference's (negative = smaller sets). Top-k is the share of traces whose true step is among the k highest-scored steps; the soft sizes are at the calibrated threshold.

| Arm | Selected | Test coverage | Test rel. size | Difference to reference | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, old loss (τ 0.05) | Soft size, log-probability (τ 0.5) | External (recal.) coverage | External rel. size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference: cross-entropy, all training data |  | 0.900 ± 0.006 | 0.452 ± 0.006 | 0 (difference taken against this row) | 8.31 ± 0.12 | 0.381 ± 0.010 | 0.651 ± 0.005 | 0.766 ± 0.003 | 0.871 ± 0.002 | 0.573 ± 0.004 | 0.456 ± 0.004 | 0.904 ± 0.000 | 0.411 ± 0.008 |
| log-probability set-size loss, learned threshold | lam 1, tau 1 | 0.894 | 0.472 | +0.020 | 8.79 | 0.384 | 0.637 | 0.758 | 0.860 | 0.594 | 0.472 | 0.902 | 0.386 |
| log-probability set-size loss, in-batch quantile | lam 0.3, tau 1 | 0.890 | 0.442 | -0.010 | 8.11 | 0.385 | 0.649 | 0.773 | 0.868 | 0.566 | 0.443 | 0.904 | 0.397 |

Threshold at the selected epoch of each final seed (evaluation discards it and recalibrates):

| Arm | Seed | Selected epoch | Training threshold | Exact quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- | --- |
| log-probability set-size loss, learned threshold | 0 | 9 | 0.985 | 0.979 | 0.006 |
| log-probability set-size loss, in-batch quantile | 0 | 16 | 0.973 | 0.972 | 0.001 |

Best validation relative set size at this α per swept value, over the other settings:

- **log-probability set-size loss, learned threshold** (9 runs): lam: 1 → 0.443, 0.3 → 0.445, 0.1 → 0.449; tau: 1 → 0.443, 0.5 → 0.443, 0.25 → 0.447
- **log-probability set-size loss, in-batch quantile** (9 runs): lam: 0.3 → 0.453, 0.1 → 0.455, 0.03 → 0.457; tau: 1 → 0.453, 0.5 → 0.456, 0.25 → 0.458

## α = 0.2, target coverage 0.8, qwen3_5_9b

Test split, calibrated on the calibration split at this α; the difference is test relative set size minus the reference's (negative = smaller sets). Top-k is the share of traces whose true step is among the k highest-scored steps; the soft sizes are at the calibrated threshold.

| Arm | Selected | Test coverage | Test rel. size | Difference to reference | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, old loss (τ 0.05) | Soft size, log-probability (τ 0.5) | External (recal.) coverage | External rel. size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference: cross-entropy, all training data |  | 0.808 ± 0.008 | 0.307 ± 0.004 | 0 (difference taken against this row) | 5.58 ± 0.07 | 0.381 ± 0.010 | 0.651 ± 0.005 | 0.766 ± 0.003 | 0.871 ± 0.002 | 0.498 ± 0.004 | 0.323 ± 0.003 | 0.807 ± 0.002 | 0.270 ± 0.004 |
| log-probability set-size loss, learned threshold | lam 0.6, tau 0.25 | 0.804 | 0.314 | +0.007 | 5.75 | 0.374 | 0.641 | 0.760 | 0.863 | 0.522 | 0.337 | 0.804 | 0.272 |
| log-probability set-size loss, in-batch quantile | lam 0.3, tau 0.25 | 0.789 | 0.294 | -0.012 | 5.36 | 0.384 | 0.644 | 0.756 | 0.862 | 0.479 | 0.314 | 0.802 | 0.267 |

Threshold at the selected epoch of each final seed (evaluation discards it and recalibrates):

| Arm | Seed | Selected epoch | Training threshold | Exact quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- | --- |
| log-probability set-size loss, learned threshold | 0 | 10 | 0.951 | 0.945 | 0.006 |
| log-probability set-size loss, in-batch quantile | 0 | 11 | 0.949 | 0.944 | 0.006 |

Best validation relative set size at this α per swept value, over the other settings:

- **log-probability set-size loss, learned threshold** (9 runs): lam: 0.6 → 0.285, 2 → 0.289, 0.2 → 0.294; tau: 0.25 → 0.285, 1 → 0.289, 0.5 → 0.290
- **log-probability set-size loss, in-batch quantile** (9 runs): lam: 0.3 → 0.284, 0.1 → 0.286, 0.03 → 0.289; tau: 0.25 → 0.284, 1 → 0.286, 0.5 → 0.287
