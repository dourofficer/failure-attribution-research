## qwen3_5_9b

Selected of 24 runs: gamma 0.05, lam 1, lr 0.001, tau 0.1 (layer 24, input 128, encoder width 64).

| Arm | α | Test coverage | Test rel. size | Test size | Empty | Top-1 | External (recal.) coverage | External rel. size | External zero-shot coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy, all training data | 0.05 | 0.943 ± 0.006 | 0.586 ± 0.023 | 10.83 ± 0.43 | 0.000 ± 0.000 | 0.381 ± 0.010 | 0.952 ± 0.001 | 0.539 ± 0.015 | 0.980 ± 0.002 |
| cross-entropy, all training data | 0.1 | 0.900 ± 0.006 | 0.452 ± 0.006 | 8.31 ± 0.12 | 0.000 ± 0.000 | 0.381 ± 0.010 | 0.904 ± 0.000 | 0.411 ± 0.008 | 0.964 ± 0.004 |
| cross-entropy, all training data | 0.2 | 0.808 ± 0.008 | 0.307 ± 0.004 | 5.58 ± 0.07 | 0.000 ± 0.000 | 0.381 ± 0.010 | 0.807 ± 0.002 | 0.270 ± 0.004 | 0.913 ± 0.008 |
| conformal training, learned threshold, 8,000 / 2,000 split | 0.05 | 0.944 ± 0.002 | 0.607 ± 0.008 | 11.25 ± 0.12 | 0.000 ± 0.000 | 0.371 ± 0.019 | 0.951 ± 0.001 | 0.547 ± 0.011 | 0.982 ± 0.006 |
| conformal training, learned threshold, 8,000 / 2,000 split | 0.1 | 0.889 ± 0.008 | 0.469 ± 0.002 | 8.62 ± 0.05 | 0.000 ± 0.000 | 0.371 ± 0.019 | 0.902 ± 0.001 | 0.418 ± 0.012 | 0.966 ± 0.005 |
| conformal training, learned threshold, 8,000 / 2,000 split | 0.2 | 0.797 ± 0.009 | 0.307 ± 0.004 | 5.60 ± 0.08 | 0.000 ± 0.000 | 0.371 ± 0.019 | 0.805 ± 0.000 | 0.271 ± 0.002 | 0.915 ± 0.009 |

Threshold at the selected epoch (evaluation discards it and recalibrates):

| Seed | Selected epoch | Training threshold | Exact 0.9 quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- |
| 0 | 9 | 0.977 | 0.973 | 0.004 |
| 1 | 5 | 0.975 | 0.978 | -0.003 |
| 2 | 10 | 0.976 | 0.973 | 0.003 |

Best validation relative set size at α = 0.1 per swept value, over the other settings:

- **gamma:** 0.05 → 0.454, 0.02 → 0.456
- **lam:** 1 → 0.454, 3 → 0.465, 10 → 0.495
- **lr:** 0.001 → 0.454, 0.0003 → 0.498
- **tau:** 0.1 → 0.454, 0.05 → 0.460

## qwen3_emb8b

Selected of 24 runs: gamma 0.05, lam 3, lr 0.001, tau 0.05 (layer 27, input 64, encoder width 64).

| Arm | α | Test coverage | Test rel. size | Test size | Empty | Top-1 | External (recal.) coverage | External rel. size | External zero-shot coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy, all training data | 0.05 | 0.939 ± 0.004 | 0.659 ± 0.018 | 12.21 ± 0.35 | 0.000 ± 0.000 | 0.266 ± 0.001 | 0.950 ± 0.000 | 0.661 ± 0.034 | 0.982 ± 0.007 |
| cross-entropy, all training data | 0.1 | 0.889 ± 0.002 | 0.541 ± 0.007 | 9.96 ± 0.10 | 0.000 ± 0.000 | 0.266 ± 0.001 | 0.901 ± 0.000 | 0.533 ± 0.012 | 0.960 ± 0.013 |
| cross-entropy, all training data | 0.2 | 0.791 ± 0.004 | 0.387 ± 0.006 | 7.06 ± 0.09 | 0.000 ± 0.000 | 0.266 ± 0.001 | 0.802 ± 0.001 | 0.378 ± 0.009 | 0.909 ± 0.012 |
| conformal training, learned threshold, 8,000 / 2,000 split | 0.05 | 0.939 ± 0.005 | 0.699 ± 0.007 | 12.98 ± 0.13 | 0.000 ± 0.000 | 0.260 ± 0.002 | 0.950 ± 0.001 | 0.652 ± 0.010 | 0.986 ± 0.007 |
| conformal training, learned threshold, 8,000 / 2,000 split | 0.1 | 0.892 ± 0.000 | 0.563 ± 0.005 | 10.40 ± 0.10 | 0.000 ± 0.000 | 0.260 ± 0.002 | 0.901 ± 0.001 | 0.531 ± 0.017 | 0.965 ± 0.007 |
| conformal training, learned threshold, 8,000 / 2,000 split | 0.2 | 0.796 ± 0.006 | 0.389 ± 0.007 | 7.12 ± 0.12 | 0.000 ± 0.000 | 0.260 ± 0.002 | 0.803 ± 0.001 | 0.383 ± 0.002 | 0.904 ± 0.017 |

Threshold at the selected epoch (evaluation discards it and recalibrates):

| Seed | Selected epoch | Training threshold | Exact 0.9 quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- |
| 0 | 7 | 0.984 | 0.983 | 0.001 |
| 1 | 13 | 0.984 | 0.983 | 0.001 |
| 2 | 9 | 0.988 | 0.984 | 0.005 |

Best validation relative set size at α = 0.1 per swept value, over the other settings:

- **gamma:** 0.05 → 0.546, 0.02 → 0.553
- **lam:** 3 → 0.546, 10 → 0.551, 1 → 0.555
- **lr:** 0.001 → 0.546, 0.0003 → 0.566
- **tau:** 0.05 → 0.546, 0.1 → 0.551
