The campaign's bar on the difference in test relative set size to the cross-entropy reference at the same α is 0.02; every arm has 1 seed (± is the standard deviation over seeds, left out when it is zero).

## α = 0.05, target coverage 0.95, qwen3_5_9b

Test split, calibrated on the calibration split at this α; the difference is test relative set size minus the reference's (negative = smaller sets). Top-k is the share of traces whose true step is among the k highest-scored steps; the soft sizes are at the calibrated threshold.

| Arm | Selected | Test coverage | Test rel. size | Difference to reference | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, old loss (τ 0.05) | Soft size, log-probability (τ 0.5) | External (recal.) coverage | External rel. size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference: cross-entropy, all training data |  | 0.943 ± 0.006 | 0.586 ± 0.023 | 0 (difference taken against this row) | 10.83 ± 0.43 | 0.381 ± 0.010 | 0.651 ± 0.005 | 0.766 ± 0.003 | 0.871 ± 0.002 | 0.606 ± 0.006 | 0.578 ± 0.022 | 0.952 ± 0.001 | 0.539 ± 0.015 |
| budget penalty, target reduction 60%, learned threshold | lam 0.11 | 0.957 | 0.637 | +0.052 | 11.87 | 0.376 | 0.635 | 0.755 | 0.867 | 0.613 | 0.629 | 0.951 | 0.554 |
| budget penalty, target reduction 70%, learned threshold | lam 0.1 | 0.956 | 0.636 | +0.050 | 11.85 | 0.376 | 0.634 | 0.755 | 0.867 | 0.613 | 0.628 | 0.951 | 0.555 |
| budget penalty, target reduction 80%, learned threshold | lam 0.1 | 0.955 | 0.635 | +0.049 | 11.83 | 0.376 | 0.634 | 0.754 | 0.866 | 0.613 | 0.627 | 0.951 | 0.555 |
| budget penalty, target reduction 60%, in-batch quantile | lam 0.032 | 0.949 | 0.593 | +0.007 | 10.98 | 0.383 | 0.635 | 0.755 | 0.869 | 0.606 | 0.585 | 0.952 | 0.546 |
| budget penalty, target reduction 70%, in-batch quantile | lam 0.091 | 0.948 | 0.592 | +0.006 | 10.95 | 0.386 | 0.652 | 0.755 | 0.862 | 0.605 | 0.581 | 0.953 | 0.549 |
| budget penalty, target reduction 80%, in-batch quantile | lam 0.09 | 0.951 | 0.600 | +0.015 | 11.12 | 0.389 | 0.653 | 0.754 | 0.863 | 0.607 | 0.588 | 0.952 | 0.546 |

Threshold at the selected epoch of each final seed (evaluation discards it and recalibrates):

| Arm | Seed | Selected epoch | Training threshold | Exact quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- | --- |
| budget penalty, target reduction 60%, learned threshold | 0 | 14 | 0.986 | 0.984 | 0.001 |
| budget penalty, target reduction 70%, learned threshold | 0 | 14 | 0.986 | 0.985 | 0.002 |
| budget penalty, target reduction 80%, learned threshold | 0 | 14 | 0.986 | 0.985 | 0.002 |
| budget penalty, target reduction 60%, in-batch quantile | 0 | 19 | 0.986 | 0.985 | 0.001 |
| budget penalty, target reduction 70%, in-batch quantile | 0 | 13 | 0.986 | 0.985 | 0.001 |
| budget penalty, target reduction 80%, in-batch quantile | 0 | 13 | 0.986 | 0.985 | 0.001 |

Best validation relative set size at this α per swept value, over the other settings:

- **budget penalty, target reduction 60%, learned threshold** (3 runs): lam: 0.11 → 0.588, 1.1 → 0.589, 0.32 → 0.597
- **budget penalty, target reduction 70%, learned threshold** (3 runs): lam: 0.1 → 0.587, 0.31 → 0.593, 1.0 → 0.595
- **budget penalty, target reduction 80%, learned threshold** (3 runs): lam: 0.1 → 0.587, 1.0 → 0.590, 0.31 → 0.591
- **budget penalty, target reduction 60%, in-batch quantile** (3 runs): lam: 0.032 → 0.607, 0.32 → 0.608, 0.095 → 0.610
- **budget penalty, target reduction 70%, in-batch quantile** (3 runs): lam: 0.091 → 0.606, 0.3 → 0.606, 0.03 → 0.607
- **budget penalty, target reduction 80%, in-batch quantile** (3 runs): lam: 0.09 → 0.605, 0.03 → 0.607, 0.3 → 0.609

## α = 0.1, target coverage 0.9, qwen3_5_9b

Test split, calibrated on the calibration split at this α; the difference is test relative set size minus the reference's (negative = smaller sets). Top-k is the share of traces whose true step is among the k highest-scored steps; the soft sizes are at the calibrated threshold.

| Arm | Selected | Test coverage | Test rel. size | Difference to reference | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, old loss (τ 0.05) | Soft size, log-probability (τ 0.5) | External (recal.) coverage | External rel. size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference: cross-entropy, all training data |  | 0.900 ± 0.006 | 0.452 ± 0.006 | 0 (difference taken against this row) | 8.31 ± 0.12 | 0.381 ± 0.010 | 0.651 ± 0.005 | 0.766 ± 0.003 | 0.871 ± 0.002 | 0.573 ± 0.004 | 0.456 ± 0.004 | 0.904 ± 0.000 | 0.411 ± 0.008 |
| budget penalty, target reduction 60%, learned threshold | lam 1.5 | 0.896 | 0.480 | +0.028 | 8.92 | 0.388 | 0.641 | 0.761 | 0.864 | 0.593 | 0.482 | 0.901 | 0.397 |
| budget penalty, target reduction 70%, learned threshold | lam 0.38 | 0.892 | 0.468 | +0.016 | 8.66 | 0.384 | 0.643 | 0.750 | 0.866 | 0.584 | 0.469 | 0.902 | 0.395 |
| budget penalty, target reduction 80%, learned threshold | lam 1.2 | 0.896 | 0.477 | +0.025 | 8.92 | 0.379 | 0.635 | 0.760 | 0.863 | 0.597 | 0.477 | 0.902 | 0.384 |
| budget penalty, target reduction 60%, in-batch quantile | lam 0.034 | 0.893 | 0.443 | -0.009 | 8.13 | 0.384 | 0.640 | 0.759 | 0.870 | 0.568 | 0.449 | 0.902 | 0.394 |
| budget penalty, target reduction 70%, in-batch quantile | lam 0.3 | 0.891 | 0.457 | +0.005 | 8.40 | 0.383 | 0.645 | 0.769 | 0.868 | 0.569 | 0.457 | 0.902 | 0.393 |
| budget penalty, target reduction 80%, in-batch quantile | lam 0.029 | 0.895 | 0.448 | -0.004 | 8.22 | 0.388 | 0.646 | 0.759 | 0.866 | 0.568 | 0.453 | 0.902 | 0.395 |

Threshold at the selected epoch of each final seed (evaluation discards it and recalibrates):

| Arm | Seed | Selected epoch | Training threshold | Exact quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- | --- |
| budget penalty, target reduction 60%, learned threshold | 0 | 7 | 0.982 | 0.978 | 0.005 |
| budget penalty, target reduction 70%, learned threshold | 0 | 9 | 0.979 | 0.973 | 0.006 |
| budget penalty, target reduction 80%, learned threshold | 0 | 9 | 0.986 | 0.981 | 0.005 |
| budget penalty, target reduction 60%, in-batch quantile | 0 | 16 | 0.974 | 0.973 | 0.001 |
| budget penalty, target reduction 70%, in-batch quantile | 0 | 11 | 0.975 | 0.972 | 0.003 |
| budget penalty, target reduction 80%, in-batch quantile | 0 | 15 | 0.974 | 0.973 | 0.001 |

Best validation relative set size at this α per swept value, over the other settings:

- **budget penalty, target reduction 60%, learned threshold** (3 runs): lam: 1.5 → 0.446, 0.46 → 0.446, 0.15 → 0.451
- **budget penalty, target reduction 70%, learned threshold** (3 runs): lam: 0.38 → 0.444, 1.3 → 0.446, 0.13 → 0.450
- **budget penalty, target reduction 80%, learned threshold** (3 runs): lam: 1.2 → 0.437, 0.37 → 0.444, 0.12 → 0.449
- **budget penalty, target reduction 60%, in-batch quantile** (3 runs): lam: 0.034 → 0.460, 0.1 → 0.461, 0.34 → 0.469
- **budget penalty, target reduction 70%, in-batch quantile** (3 runs): lam: 0.3 → 0.457, 0.03 → 0.460, 0.09 → 0.461
- **budget penalty, target reduction 80%, in-batch quantile** (3 runs): lam: 0.029 → 0.458, 0.088 → 0.459, 0.29 → 0.467

## α = 0.2, target coverage 0.8, qwen3_5_9b

Test split, calibrated on the calibration split at this α; the difference is test relative set size minus the reference's (negative = smaller sets). Top-k is the share of traces whose true step is among the k highest-scored steps; the soft sizes are at the calibrated threshold.

| Arm | Selected | Test coverage | Test rel. size | Difference to reference | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, old loss (τ 0.05) | Soft size, log-probability (τ 0.5) | External (recal.) coverage | External rel. size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference: cross-entropy, all training data |  | 0.808 ± 0.008 | 0.307 ± 0.004 | 0 (difference taken against this row) | 5.58 ± 0.07 | 0.381 ± 0.010 | 0.651 ± 0.005 | 0.766 ± 0.003 | 0.871 ± 0.002 | 0.498 ± 0.004 | 0.323 ± 0.003 | 0.807 ± 0.002 | 0.270 ± 0.004 |
| budget penalty, target reduction 60%, learned threshold | lam 12.0 | 0.791 | 0.293 | -0.014 | 5.36 | 0.381 | 0.647 | 0.766 | 0.868 | 0.498 | 0.316 | 0.804 | 0.259 |
| budget penalty, target reduction 70%, learned threshold | lam 1.0 | 0.800 | 0.307 | +0.000 | 5.62 | 0.376 | 0.640 | 0.758 | 0.867 | 0.508 | 0.327 | 0.804 | 0.269 |
| budget penalty, target reduction 80%, learned threshold | lam 0.67 | 0.796 | 0.304 | -0.003 | 5.56 | 0.373 | 0.641 | 0.757 | 0.863 | 0.512 | 0.326 | 0.804 | 0.272 |
| budget penalty, target reduction 60%, in-batch quantile | lam 0.4 | 0.814 | 0.306 | -0.000 | 5.58 | 0.387 | 0.640 | 0.767 | 0.860 | 0.493 | 0.324 | 0.804 | 0.263 |
| budget penalty, target reduction 70%, in-batch quantile | lam 0.15 | 0.803 | 0.303 | -0.004 | 5.51 | 0.376 | 0.656 | 0.766 | 0.868 | 0.489 | 0.322 | 0.803 | 0.264 |
| budget penalty, target reduction 80%, in-batch quantile | lam 0.37 | 0.801 | 0.305 | -0.001 | 5.57 | 0.368 | 0.665 | 0.764 | 0.853 | 0.490 | 0.325 | 0.805 | 0.261 |

Threshold at the selected epoch of each final seed (evaluation discards it and recalibrates):

| Arm | Seed | Selected epoch | Training threshold | Exact quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- | --- |
| budget penalty, target reduction 60%, learned threshold | 0 | 10 | 0.947 | 0.940 | 0.007 |
| budget penalty, target reduction 70%, learned threshold | 0 | 10 | 0.944 | 0.937 | 0.007 |
| budget penalty, target reduction 80%, learned threshold | 0 | 10 | 0.949 | 0.941 | 0.008 |
| budget penalty, target reduction 60%, in-batch quantile | 0 | 15 | 0.947 | 0.942 | 0.005 |
| budget penalty, target reduction 70%, in-batch quantile | 0 | 10 | 0.947 | 0.945 | 0.003 |
| budget penalty, target reduction 80%, in-batch quantile | 0 | 9 | 0.949 | 0.946 | 0.003 |

Best validation relative set size at this α per swept value, over the other settings:

- **budget penalty, target reduction 60%, learned threshold** (3 runs): lam: 12.0 → 0.286, 3.5 → 0.288, 1.2 → 0.290
- **budget penalty, target reduction 70%, learned threshold** (3 runs): lam: 1.0 → 0.286, 3.4 → 0.290, 0.34 → 0.291
- **budget penalty, target reduction 80%, learned threshold** (3 runs): lam: 0.67 → 0.285, 2.2 → 0.289, 0.22 → 0.293
- **budget penalty, target reduction 60%, in-batch quantile** (3 runs): lam: 0.4 → 0.286, 0.13 → 0.288, 1.3 → 0.290
- **budget penalty, target reduction 70%, in-batch quantile** (3 runs): lam: 0.15 → 0.286, 0.48 → 0.286, 0.048 → 0.287
- **budget penalty, target reduction 80%, in-batch quantile** (3 runs): lam: 0.37 → 0.285, 0.11 → 0.288, 0.037 → 0.290
