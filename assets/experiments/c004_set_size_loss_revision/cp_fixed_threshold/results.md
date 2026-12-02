The campaign's bar on the difference in test relative set size to the cross-entropy reference at the same α is 0.02; every arm has 1 seed (± is the standard deviation over seeds, left out when it is zero).

## α = 0.05, target coverage 0.95, qwen3_5_9b

Test split, calibrated on the calibration split at this α; the difference is test relative set size minus the reference's (negative = smaller sets). Top-k is the share of traces whose true step is among the k highest-scored steps; the soft sizes are at the calibrated threshold.

| Arm | Selected | Test coverage | Test rel. size | Difference to reference | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, old loss (τ 0.05) | Soft size, log-probability (τ 0.5) | External (recal.) coverage | External rel. size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference: cross-entropy, all training data |  | 0.943 ± 0.006 | 0.586 ± 0.023 | 0 (difference taken against this row) | 10.83 ± 0.43 | 0.381 ± 0.010 | 0.651 ± 0.005 | 0.766 ± 0.003 | 0.871 ± 0.002 | 0.606 ± 0.006 | 0.578 ± 0.022 | 0.952 ± 0.001 | 0.539 ± 0.015 |
| fixed threshold 0.7 | lam 0.3 | 0.950 | 0.615 | +0.030 | 11.45 | 0.387 | 0.634 | 0.752 | 0.856 | 0.609 | 0.608 | 0.950 | 0.576 |
| fixed threshold 0.8 | lam 0.3 | 0.949 | 0.609 | +0.023 | 11.33 | 0.388 | 0.634 | 0.752 | 0.857 | 0.608 | 0.602 | 0.950 | 0.576 |
| fixed threshold 0.9 | lam 0.3 | 0.951 | 0.616 | +0.030 | 11.47 | 0.387 | 0.637 | 0.751 | 0.856 | 0.609 | 0.609 | 0.950 | 0.577 |
| fixed threshold 0.991 (the cross-entropy baseline's calibrated threshold) | lam 1 | 0.958 | 0.619 | +0.034 | 11.62 | 0.383 | 0.631 | 0.757 | 0.866 | 0.614 | 0.618 | 0.952 | 0.520 |

Threshold at the selected epoch of each final seed (evaluation discards it and recalibrates):

| Arm | Seed | Selected epoch | Training threshold | Exact quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- | --- |
| fixed threshold 0.7 | 0 | 15 | 0.700 |  |  |
| fixed threshold 0.8 | 0 | 15 | 0.800 |  |  |
| fixed threshold 0.9 | 0 | 15 | 0.900 |  |  |
| fixed threshold 0.991 (the cross-entropy baseline's calibrated threshold) | 0 | 9 | 0.991 |  |  |

Best validation relative set size at this α per swept value, over the other settings:

- **fixed threshold 0.7** (3 runs): lam: 0.3 → 0.588, 1 → 0.590, 0.1 → 0.591
- **fixed threshold 0.8** (3 runs): lam: 0.3 → 0.587, 1 → 0.588, 0.1 → 0.590
- **fixed threshold 0.9** (3 runs): lam: 0.3 → 0.585, 0.1 → 0.588, 1 → 0.592
- **fixed threshold 0.991 (the cross-entropy baseline's calibrated threshold)** (3 runs): lam: 1 → 0.585, 0.3 → 0.587, 0.1 → 0.587

## α = 0.1, target coverage 0.9, qwen3_5_9b

Test split, calibrated on the calibration split at this α; the difference is test relative set size minus the reference's (negative = smaller sets). Top-k is the share of traces whose true step is among the k highest-scored steps; the soft sizes are at the calibrated threshold.

| Arm | Selected | Test coverage | Test rel. size | Difference to reference | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, old loss (τ 0.05) | Soft size, log-probability (τ 0.5) | External (recal.) coverage | External rel. size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference: cross-entropy, all training data |  | 0.900 ± 0.006 | 0.452 ± 0.006 | 0 (difference taken against this row) | 8.31 ± 0.12 | 0.381 ± 0.010 | 0.651 ± 0.005 | 0.766 ± 0.003 | 0.871 ± 0.002 | 0.573 ± 0.004 | 0.456 ± 0.004 | 0.904 ± 0.000 | 0.411 ± 0.008 |
| fixed threshold 0.7 | lam 1 | 0.894 | 0.470 | +0.018 | 8.66 | 0.395 | 0.639 | 0.767 | 0.862 | 0.578 | 0.472 | 0.903 | 0.402 |
| fixed threshold 0.8 | lam 1 | 0.896 | 0.474 | +0.022 | 8.74 | 0.392 | 0.641 | 0.766 | 0.862 | 0.580 | 0.476 | 0.903 | 0.399 |
| fixed threshold 0.9 | lam 0.3 | 0.892 | 0.471 | +0.018 | 8.67 | 0.393 | 0.640 | 0.765 | 0.865 | 0.579 | 0.473 | 0.903 | 0.399 |
| fixed threshold 0.982 (the cross-entropy baseline's calibrated threshold) | lam 0.3 | 0.890 | 0.469 | +0.017 | 8.66 | 0.395 | 0.638 | 0.767 | 0.863 | 0.583 | 0.469 | 0.902 | 0.388 |

Threshold at the selected epoch of each final seed (evaluation discards it and recalibrates):

| Arm | Seed | Selected epoch | Training threshold | Exact quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- | --- |
| fixed threshold 0.7 | 0 | 9 | 0.700 |  |  |
| fixed threshold 0.8 | 0 | 9 | 0.800 |  |  |
| fixed threshold 0.9 | 0 | 9 | 0.900 |  |  |
| fixed threshold 0.982 (the cross-entropy baseline's calibrated threshold) | 0 | 9 | 0.982 |  |  |

Best validation relative set size at this α per swept value, over the other settings:

- **fixed threshold 0.7** (3 runs): lam: 1 → 0.452, 0.3 → 0.457, 0.1 → 0.457
- **fixed threshold 0.8** (3 runs): lam: 1 → 0.453, 0.3 → 0.456, 0.1 → 0.457
- **fixed threshold 0.9** (3 runs): lam: 0.3 → 0.453, 0.1 → 0.456, 1 → 0.458
- **fixed threshold 0.982 (the cross-entropy baseline's calibrated threshold)** (3 runs): lam: 0.3 → 0.450, 0.1 → 0.453, 1 → 0.455

## α = 0.2, target coverage 0.8, qwen3_5_9b

Test split, calibrated on the calibration split at this α; the difference is test relative set size minus the reference's (negative = smaller sets). Top-k is the share of traces whose true step is among the k highest-scored steps; the soft sizes are at the calibrated threshold.

| Arm | Selected | Test coverage | Test rel. size | Difference to reference | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, old loss (τ 0.05) | Soft size, log-probability (τ 0.5) | External (recal.) coverage | External rel. size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference: cross-entropy, all training data |  | 0.808 ± 0.008 | 0.307 ± 0.004 | 0 (difference taken against this row) | 5.58 ± 0.07 | 0.381 ± 0.010 | 0.651 ± 0.005 | 0.766 ± 0.003 | 0.871 ± 0.002 | 0.498 ± 0.004 | 0.323 ± 0.003 | 0.807 ± 0.002 | 0.270 ± 0.004 |
| fixed threshold 0.7 | lam 2 | 0.804 | 0.311 | +0.005 | 5.66 | 0.373 | 0.641 | 0.761 | 0.857 | 0.484 | 0.329 | 0.806 | 0.271 |
| fixed threshold 0.8 | lam 2 | 0.794 | 0.308 | +0.002 | 5.60 | 0.391 | 0.634 | 0.745 | 0.860 | 0.493 | 0.328 | 0.804 | 0.277 |
| fixed threshold 0.9 | lam 2 | 0.797 | 0.316 | +0.010 | 5.73 | 0.386 | 0.644 | 0.760 | 0.855 | 0.507 | 0.345 | 0.804 | 0.288 |
| fixed threshold 0.961 (the cross-entropy baseline's calibrated threshold) | lam 0.6 | 0.787 | 0.302 | -0.005 | 5.51 | 0.384 | 0.643 | 0.760 | 0.861 | 0.507 | 0.327 | 0.805 | 0.272 |

Threshold at the selected epoch of each final seed (evaluation discards it and recalibrates):

| Arm | Seed | Selected epoch | Training threshold | Exact quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- | --- |
| fixed threshold 0.7 | 0 | 8 | 0.700 |  |  |
| fixed threshold 0.8 | 0 | 13 | 0.800 |  |  |
| fixed threshold 0.9 | 0 | 10 | 0.900 |  |  |
| fixed threshold 0.961 (the cross-entropy baseline's calibrated threshold) | 0 | 6 | 0.961 |  |  |

Best validation relative set size at this α per swept value, over the other settings:

- **fixed threshold 0.7** (3 runs): lam: 2 → 0.298, 0.6 → 0.300, 0.2 → 0.301
- **fixed threshold 0.8** (3 runs): lam: 2 → 0.293, 0.2 → 0.303, 0.6 → 0.303
- **fixed threshold 0.9** (3 runs): lam: 2 → 0.300, 0.6 → 0.300, 0.2 → 0.304
- **fixed threshold 0.961 (the cross-entropy baseline's calibrated threshold)** (3 runs): lam: 0.6 → 0.298, 0.2 → 0.301, 2 → 0.312
