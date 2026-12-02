The campaign's bar on the difference in test relative set size to the cross-entropy reference at the same α is 0.02; every arm has 1 seed (± is the standard deviation over seeds, left out when it is zero).

## α = 0.05, target coverage 0.95, qwen3_5_9b

Test split, calibrated on the calibration split at this α; the difference is test relative set size minus the reference's (negative = smaller sets). Top-k is the share of traces whose true step is among the k highest-scored steps; the soft sizes are at the calibrated threshold.

| Arm | Selected | Test coverage | Test rel. size | Difference to reference | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, old loss (τ 0.05) | Soft size, log-probability (τ 0.5) | External (recal.) coverage | External rel. size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference: cross-entropy, all training data |  | 1.000 | 1.000 | 0 (difference taken against this row) | 17.19 | 0.125 ± 0.051 | 0.312 | 0.562 | 0.750 | 1.000 | 1.000 | 1.000 | 1.000 |
| log-probability set-size loss, learned threshold | lam 0.1, tau 0.25 | 1.000 | 1.000 | +0.000 | 17.19 | 0.062 | 0.125 | 0.250 | 0.562 | 1.000 | 1.000 | 1.000 | 1.000 |
| log-probability set-size loss, in-batch quantile | lam 0.03, tau 0.25 | 1.000 | 1.000 | +0.000 | 17.19 | 0.000 | 0.125 | 0.250 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 |

Threshold at the selected epoch of each final seed (evaluation discards it and recalibrates):

| Arm | Seed | Selected epoch | Training threshold | Exact quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- | --- |
| log-probability set-size loss, learned threshold | 0 | 0 | 0.595 | 0.964 | -0.369 |
| log-probability set-size loss, in-batch quantile | 0 | 0 | 0.970 | 0.972 | -0.002 |

Best validation relative set size at this α per swept value, over the other settings:

- **log-probability set-size loss, learned threshold** (2 runs): lam: 0.1 → 1.000; tau: 0.25 → 1.000, 0.5 → 1.000
- **log-probability set-size loss, in-batch quantile** (2 runs): lam: 0.03 → 1.000; tau: 0.25 → 1.000, 0.5 → 1.000

## α = 0.1, target coverage 0.9, qwen3_5_9b

Test split, calibrated on the calibration split at this α; the difference is test relative set size minus the reference's (negative = smaller sets). Top-k is the share of traces whose true step is among the k highest-scored steps; the soft sizes are at the calibrated threshold.

| Arm | Selected | Test coverage | Test rel. size | Difference to reference | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, old loss (τ 0.05) | Soft size, log-probability (τ 0.5) | External (recal.) coverage | External rel. size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference: cross-entropy, all training data |  | 0.938 ± 0.088 | 0.876 ± 0.127 | 0 (difference taken against this row) | 15.04 ± 2.21 | 0.125 ± 0.051 | 0.312 | 0.562 | 0.750 | 0.661 | 0.814 | 1.000 | 1.000 |
| log-probability set-size loss, learned threshold | lam 0.1, tau 0.25 | 1.000 | 1.000 | +0.124 | 17.19 | 0.062 | 0.125 | 0.250 | 0.562 | 0.705 | 0.931 | 1.000 | 1.000 |
| log-probability set-size loss, in-batch quantile | lam 0.03, tau 0.25 | 1.000 | 0.997 | +0.121 | 17.12 | 0.000 | 0.125 | 0.250 | 0.500 | 0.692 | 0.900 | 1.000 | 1.000 |

Threshold at the selected epoch of each final seed (evaluation discards it and recalibrates):

| Arm | Seed | Selected epoch | Training threshold | Exact quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- | --- |
| log-probability set-size loss, learned threshold | 0 | 0 | 0.590 | 0.961 | -0.371 |
| log-probability set-size loss, in-batch quantile | 0 | 0 | 0.970 | 0.969 | 0.001 |

Best validation relative set size at this α per swept value, over the other settings:

- **log-probability set-size loss, learned threshold** (2 runs): lam: 0.1 → 1.000; tau: 0.25 → 1.000, 0.5 → 1.000
- **log-probability set-size loss, in-batch quantile** (2 runs): lam: 0.03 → 1.000; tau: 0.25 → 1.000, 0.5 → 1.000

## α = 0.2, target coverage 0.8, qwen3_5_9b

Test split, calibrated on the calibration split at this α; the difference is test relative set size minus the reference's (negative = smaller sets). Top-k is the share of traces whose true step is among the k highest-scored steps; the soft sizes are at the calibrated threshold.

| Arm | Selected | Test coverage | Test rel. size | Difference to reference | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, old loss (τ 0.05) | Soft size, log-probability (τ 0.5) | External (recal.) coverage | External rel. size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference: cross-entropy, all training data |  | 0.854 ± 0.118 | 0.777 ± 0.201 | 0 (difference taken against this row) | 13.31 ± 3.48 | 0.125 ± 0.051 | 0.312 | 0.562 | 0.750 | 0.638 | 0.746 | 0.893 ± 0.003 | 0.792 ± 0.047 |
| log-probability set-size loss, learned threshold | lam 0.2, tau 0.25 | 0.812 | 0.869 | +0.092 | 14.88 | 0.062 | 0.125 | 0.250 | 0.562 | 0.616 | 0.702 | 0.897 | 0.881 |
| log-probability set-size loss, in-batch quantile | lam 0.03, tau 0.25 | 0.875 | 0.883 | +0.106 | 15.12 | 0.000 | 0.125 | 0.250 | 0.500 | 0.619 | 0.706 | 0.911 | 0.906 |

Threshold at the selected epoch of each final seed (evaluation discards it and recalibrates):

| Arm | Seed | Selected epoch | Training threshold | Exact quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- | --- |
| log-probability set-size loss, learned threshold | 0 | 1 | 0.660 | 0.946 | -0.286 |
| log-probability set-size loss, in-batch quantile | 0 | 0 | 0.970 | 0.964 | 0.006 |

Best validation relative set size at this α per swept value, over the other settings:

- **log-probability set-size loss, learned threshold** (2 runs): lam: 0.2 → 0.668; tau: 0.25 → 0.668, 0.5 → 0.668
- **log-probability set-size loss, in-batch quantile** (2 runs): lam: 0.03 → 0.789; tau: 0.25 → 0.789, 0.5 → 0.792
