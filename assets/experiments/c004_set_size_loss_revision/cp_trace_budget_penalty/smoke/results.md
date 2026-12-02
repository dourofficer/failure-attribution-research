The campaign's bar on the difference in test relative set size to the cross-entropy reference at the same α is 0.02; every arm has 1 seed (± is the standard deviation over seeds, left out when it is zero).

## α = 0.05, target coverage 0.95, qwen3_5_9b

Test split, calibrated on the calibration split at this α; the difference is test relative set size minus the reference's (negative = smaller sets). Top-k is the share of traces whose true step is among the k highest-scored steps; the soft sizes are at the calibrated threshold.

| Arm | Selected | Test coverage | Test rel. size | Difference to reference | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, old loss (τ 0.05) | Soft size, log-probability (τ 0.5) | External (recal.) coverage | External rel. size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference: cross-entropy, all training data |  | 1.000 | 1.000 | 0 (difference taken against this row) | 17.19 | 0.125 ± 0.051 | 0.312 | 0.562 | 0.750 | 1.000 | 1.000 | 1.000 | 1.000 |
| budget penalty, target reduction 60%, learned threshold | lam 0.11 | 1.000 | 1.000 | +0.000 | 17.19 | 0.062 | 0.125 | 0.250 | 0.562 | 1.000 | 1.000 | 1.000 | 1.000 |
| budget penalty, target reduction 70%, learned threshold | lam 0.1 | 1.000 | 1.000 | +0.000 | 17.19 | 0.062 | 0.125 | 0.250 | 0.562 | 1.000 | 1.000 | 1.000 | 1.000 |
| budget penalty, target reduction 80%, learned threshold | lam 0.1 | 1.000 | 1.000 | +0.000 | 17.19 | 0.062 | 0.125 | 0.250 | 0.562 | 1.000 | 1.000 | 1.000 | 1.000 |
| budget penalty, target reduction 60%, in-batch quantile | lam 0.032 | 1.000 | 1.000 | +0.000 | 17.19 | 0.000 | 0.125 | 0.250 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 |
| budget penalty, target reduction 70%, in-batch quantile | lam 0.03 | 1.000 | 1.000 | +0.000 | 17.19 | 0.000 | 0.125 | 0.250 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 |
| budget penalty, target reduction 80%, in-batch quantile | lam 0.03 | 1.000 | 1.000 | +0.000 | 17.19 | 0.000 | 0.125 | 0.250 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 |

Threshold at the selected epoch of each final seed (evaluation discards it and recalibrates):

| Arm | Seed | Selected epoch | Training threshold | Exact quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- | --- |
| budget penalty, target reduction 60%, learned threshold | 0 | 0 | 0.595 | 0.964 | -0.369 |
| budget penalty, target reduction 70%, learned threshold | 0 | 0 | 0.595 | 0.964 | -0.369 |
| budget penalty, target reduction 80%, learned threshold | 0 | 0 | 0.595 | 0.964 | -0.369 |
| budget penalty, target reduction 60%, in-batch quantile | 0 | 0 | 0.970 | 0.972 | -0.002 |
| budget penalty, target reduction 70%, in-batch quantile | 0 | 0 | 0.970 | 0.972 | -0.002 |
| budget penalty, target reduction 80%, in-batch quantile | 0 | 0 | 0.970 | 0.972 | -0.002 |

Best validation relative set size at this α per swept value, over the other settings:

- **budget penalty, target reduction 60%, learned threshold** (1 runs): lam: 0.11 → 1.000
- **budget penalty, target reduction 70%, learned threshold** (1 runs): lam: 0.1 → 1.000
- **budget penalty, target reduction 80%, learned threshold** (1 runs): lam: 0.1 → 1.000
- **budget penalty, target reduction 60%, in-batch quantile** (1 runs): lam: 0.032 → 1.000
- **budget penalty, target reduction 70%, in-batch quantile** (1 runs): lam: 0.03 → 1.000
- **budget penalty, target reduction 80%, in-batch quantile** (1 runs): lam: 0.03 → 1.000

## α = 0.1, target coverage 0.9, qwen3_5_9b

Test split, calibrated on the calibration split at this α; the difference is test relative set size minus the reference's (negative = smaller sets). Top-k is the share of traces whose true step is among the k highest-scored steps; the soft sizes are at the calibrated threshold.

| Arm | Selected | Test coverage | Test rel. size | Difference to reference | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, old loss (τ 0.05) | Soft size, log-probability (τ 0.5) | External (recal.) coverage | External rel. size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference: cross-entropy, all training data |  | 0.938 ± 0.088 | 0.876 ± 0.127 | 0 (difference taken against this row) | 15.04 ± 2.21 | 0.125 ± 0.051 | 0.312 | 0.562 | 0.750 | 0.661 | 0.814 | 1.000 | 1.000 |
| budget penalty, target reduction 60%, learned threshold | lam 0.15 | 1.000 | 1.000 | +0.124 | 17.19 | 0.062 | 0.125 | 0.250 | 0.562 | 0.705 | 0.931 | 1.000 | 1.000 |
| budget penalty, target reduction 70%, learned threshold | lam 0.13 | 1.000 | 1.000 | +0.124 | 17.19 | 0.062 | 0.125 | 0.250 | 0.562 | 0.705 | 0.931 | 1.000 | 1.000 |
| budget penalty, target reduction 80%, learned threshold | lam 0.12 | 1.000 | 1.000 | +0.124 | 17.19 | 0.062 | 0.125 | 0.250 | 0.562 | 0.705 | 0.931 | 1.000 | 1.000 |
| budget penalty, target reduction 60%, in-batch quantile | lam 0.034 | 1.000 | 0.997 | +0.121 | 17.12 | 0.000 | 0.125 | 0.250 | 0.500 | 0.692 | 0.900 | 1.000 | 1.000 |
| budget penalty, target reduction 70%, in-batch quantile | lam 0.03 | 1.000 | 0.997 | +0.121 | 17.12 | 0.000 | 0.125 | 0.250 | 0.500 | 0.692 | 0.900 | 1.000 | 1.000 |
| budget penalty, target reduction 80%, in-batch quantile | lam 0.029 | 1.000 | 0.997 | +0.121 | 17.12 | 0.000 | 0.125 | 0.250 | 0.500 | 0.692 | 0.900 | 1.000 | 1.000 |

Threshold at the selected epoch of each final seed (evaluation discards it and recalibrates):

| Arm | Seed | Selected epoch | Training threshold | Exact quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- | --- |
| budget penalty, target reduction 60%, learned threshold | 0 | 0 | 0.590 | 0.961 | -0.371 |
| budget penalty, target reduction 70%, learned threshold | 0 | 0 | 0.590 | 0.961 | -0.371 |
| budget penalty, target reduction 80%, learned threshold | 0 | 0 | 0.590 | 0.961 | -0.371 |
| budget penalty, target reduction 60%, in-batch quantile | 0 | 0 | 0.970 | 0.969 | 0.001 |
| budget penalty, target reduction 70%, in-batch quantile | 0 | 0 | 0.970 | 0.969 | 0.001 |
| budget penalty, target reduction 80%, in-batch quantile | 0 | 0 | 0.970 | 0.969 | 0.001 |

Best validation relative set size at this α per swept value, over the other settings:

- **budget penalty, target reduction 60%, learned threshold** (1 runs): lam: 0.15 → 1.000
- **budget penalty, target reduction 70%, learned threshold** (1 runs): lam: 0.13 → 1.000
- **budget penalty, target reduction 80%, learned threshold** (1 runs): lam: 0.12 → 1.000
- **budget penalty, target reduction 60%, in-batch quantile** (1 runs): lam: 0.034 → 1.000
- **budget penalty, target reduction 70%, in-batch quantile** (1 runs): lam: 0.03 → 1.000
- **budget penalty, target reduction 80%, in-batch quantile** (1 runs): lam: 0.029 → 1.000

## α = 0.2, target coverage 0.8, qwen3_5_9b

Test split, calibrated on the calibration split at this α; the difference is test relative set size minus the reference's (negative = smaller sets). Top-k is the share of traces whose true step is among the k highest-scored steps; the soft sizes are at the calibrated threshold.

| Arm | Selected | Test coverage | Test rel. size | Difference to reference | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, old loss (τ 0.05) | Soft size, log-probability (τ 0.5) | External (recal.) coverage | External rel. size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference: cross-entropy, all training data |  | 0.854 ± 0.118 | 0.777 ± 0.201 | 0 (difference taken against this row) | 13.31 ± 3.48 | 0.125 ± 0.051 | 0.312 | 0.562 | 0.750 | 0.638 | 0.746 | 0.893 ± 0.003 | 0.792 ± 0.047 |
| budget penalty, target reduction 60%, learned threshold | lam 1.2 | 0.812 | 0.869 | +0.092 | 14.88 | 0.062 | 0.125 | 0.250 | 0.562 | 0.616 | 0.702 | 0.897 | 0.881 |
| budget penalty, target reduction 70%, learned threshold | lam 0.34 | 0.812 | 0.869 | +0.092 | 14.88 | 0.062 | 0.125 | 0.250 | 0.562 | 0.616 | 0.702 | 0.897 | 0.881 |
| budget penalty, target reduction 80%, learned threshold | lam 0.22 | 0.812 | 0.869 | +0.092 | 14.88 | 0.062 | 0.125 | 0.250 | 0.562 | 0.616 | 0.702 | 0.897 | 0.881 |
| budget penalty, target reduction 60%, in-batch quantile | lam 0.13 | 0.875 | 0.879 | +0.102 | 15.06 | 0.000 | 0.125 | 0.250 | 0.500 | 0.619 | 0.708 | 0.910 | 0.904 |
| budget penalty, target reduction 70%, in-batch quantile | lam 0.048 | 0.875 | 0.879 | +0.102 | 15.06 | 0.000 | 0.125 | 0.250 | 0.500 | 0.619 | 0.706 | 0.911 | 0.905 |
| budget penalty, target reduction 80%, in-batch quantile | lam 0.037 | 0.875 | 0.868 | +0.092 | 14.88 | 0.000 | 0.125 | 0.312 | 0.500 | 0.619 | 0.705 | 0.911 | 0.896 |

Threshold at the selected epoch of each final seed (evaluation discards it and recalibrates):

| Arm | Seed | Selected epoch | Training threshold | Exact quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- | --- |
| budget penalty, target reduction 60%, learned threshold | 0 | 1 | 0.660 | 0.946 | -0.286 |
| budget penalty, target reduction 70%, learned threshold | 0 | 1 | 0.660 | 0.946 | -0.286 |
| budget penalty, target reduction 80%, learned threshold | 0 | 1 | 0.660 | 0.946 | -0.286 |
| budget penalty, target reduction 60%, in-batch quantile | 0 | 0 | 0.970 | 0.964 | 0.006 |
| budget penalty, target reduction 70%, in-batch quantile | 0 | 0 | 0.970 | 0.964 | 0.006 |
| budget penalty, target reduction 80%, in-batch quantile | 0 | 1 | 0.953 | 0.959 | -0.006 |

Best validation relative set size at this α per swept value, over the other settings:

- **budget penalty, target reduction 60%, learned threshold** (1 runs): lam: 1.2 → 0.668
- **budget penalty, target reduction 70%, learned threshold** (1 runs): lam: 0.34 → 0.668
- **budget penalty, target reduction 80%, learned threshold** (1 runs): lam: 0.22 → 0.668
- **budget penalty, target reduction 60%, in-batch quantile** (1 runs): lam: 0.13 → 0.787
- **budget penalty, target reduction 70%, in-batch quantile** (1 runs): lam: 0.048 → 0.790
- **budget penalty, target reduction 80%, in-batch quantile** (1 runs): lam: 0.037 → 0.792
