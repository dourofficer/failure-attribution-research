## qwen3_5_9b

Selected of 12 runs: lam 1, lr 0.001, tau 0.05 (layer 24, input 128, encoder width 64).

| Arm | α | Test coverage | Test rel. size | Test size | Empty | Top-1 | External (recal.) coverage | External rel. size | External zero-shot coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy, all training data | 0.05 | 0.943 ± 0.006 | 0.586 ± 0.023 | 10.83 ± 0.43 | 0.000 ± 0.000 | 0.381 ± 0.010 | 0.952 ± 0.001 | 0.539 ± 0.015 | 0.980 ± 0.002 |
| cross-entropy, all training data | 0.1 | 0.900 ± 0.006 | 0.452 ± 0.006 | 8.31 ± 0.12 | 0.000 ± 0.000 | 0.381 ± 0.010 | 0.904 ± 0.000 | 0.411 ± 0.008 | 0.964 ± 0.004 |
| cross-entropy, all training data | 0.2 | 0.808 ± 0.008 | 0.307 ± 0.004 | 5.58 ± 0.07 | 0.000 ± 0.000 | 0.381 ± 0.010 | 0.807 ± 0.002 | 0.270 ± 0.004 | 0.913 ± 0.008 |
| conformal training, in-batch quantile, all training data | 0.05 | 0.944 ± 0.001 | 0.603 ± 0.011 | 11.13 ± 0.23 | 0.000 ± 0.000 | 0.373 ± 0.010 | 0.952 ± 0.000 | 0.562 ± 0.015 | 0.983 ± 0.004 |
| conformal training, in-batch quantile, all training data | 0.1 | 0.895 ± 0.004 | 0.464 ± 0.004 | 8.50 ± 0.08 | 0.000 ± 0.000 | 0.373 ± 0.010 | 0.902 ± 0.001 | 0.425 ± 0.008 | 0.965 ± 0.001 |
| conformal training, in-batch quantile, all training data | 0.2 | 0.803 ± 0.004 | 0.307 ± 0.008 | 5.56 ± 0.15 | 0.000 ± 0.000 | 0.373 ± 0.010 | 0.805 ± 0.000 | 0.277 ± 0.009 | 0.920 ± 0.007 |

Threshold at the selected epoch (evaluation discards it and recalibrates):

| Seed | Selected epoch | Training threshold | Exact 0.9 quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- |
| 0 | 12 | 0.972 | 0.972 | -0.000 |
| 1 | 13 | 0.972 | 0.970 | 0.003 |
| 2 | 18 | 0.972 | 0.970 | 0.002 |

Best validation relative set size at α = 0.1 per swept value, over the other settings:

- **lam:** 1 → 0.465, 3 → 0.468, 10 → 0.514
- **lr:** 0.001 → 0.465, 0.0003 → 0.501
- **tau:** 0.05 → 0.465, 0.1 → 0.466

## qwen3_emb8b

Selected of 12 runs: lam 1, lr 0.001, tau 0.05 (layer 27, input 64, encoder width 64).

| Arm | α | Test coverage | Test rel. size | Test size | Empty | Top-1 | External (recal.) coverage | External rel. size | External zero-shot coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy, all training data | 0.05 | 0.939 ± 0.004 | 0.659 ± 0.018 | 12.21 ± 0.35 | 0.000 ± 0.000 | 0.266 ± 0.001 | 0.950 ± 0.000 | 0.661 ± 0.034 | 0.982 ± 0.007 |
| cross-entropy, all training data | 0.1 | 0.889 ± 0.002 | 0.541 ± 0.007 | 9.96 ± 0.10 | 0.000 ± 0.000 | 0.266 ± 0.001 | 0.901 ± 0.000 | 0.533 ± 0.012 | 0.960 ± 0.013 |
| cross-entropy, all training data | 0.2 | 0.791 ± 0.004 | 0.387 ± 0.006 | 7.06 ± 0.09 | 0.000 ± 0.000 | 0.266 ± 0.001 | 0.802 ± 0.001 | 0.378 ± 0.009 | 0.909 ± 0.012 |
| conformal training, in-batch quantile, all training data | 0.05 | 0.939 ± 0.002 | 0.678 ± 0.003 | 12.50 ± 0.04 | 0.000 ± 0.000 | 0.254 ± 0.005 | 0.950 ± 0.000 | 0.664 ± 0.012 | 0.986 ± 0.001 |
| conformal training, in-batch quantile, all training data | 0.1 | 0.894 ± 0.002 | 0.557 ± 0.005 | 10.20 ± 0.07 | 0.000 ± 0.000 | 0.254 ± 0.005 | 0.902 ± 0.001 | 0.534 ± 0.010 | 0.970 ± 0.003 |
| conformal training, in-batch quantile, all training data | 0.2 | 0.803 ± 0.006 | 0.396 ± 0.012 | 7.16 ± 0.22 | 0.000 ± 0.000 | 0.254 ± 0.005 | 0.804 ± 0.000 | 0.389 ± 0.009 | 0.927 ± 0.007 |

Threshold at the selected epoch (evaluation discards it and recalibrates):

| Seed | Selected epoch | Training threshold | Exact 0.9 quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- |
| 0 | 17 | 0.971 | 0.970 | 0.001 |
| 1 | 11 | 0.972 | 0.973 | -0.001 |
| 2 | 19 | 0.970 | 0.970 | -0.000 |

Best validation relative set size at α = 0.1 per swept value, over the other settings:

- **lam:** 1 → 0.540, 3 → 0.563, 10 → 0.604
- **lr:** 0.001 → 0.540, 0.0003 → 0.559
- **tau:** 0.05 → 0.540, 0.1 → 0.543
