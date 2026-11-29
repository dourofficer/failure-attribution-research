## qwen3_5_9b

Selected of 4 runs: gamma 0.02, lam 0.5, lr 0.001, tau 0.1 (layer 8, input 4096, encoder width 64).

| Arm | α | Test coverage | Test rel. size | Test size | Empty | Top-1 | External (recal.) coverage | External rel. size | External zero-shot coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy, all training data | 0.05 | 1.000 ± 0.000 | 1.000 ± 0.000 | 17.19 ± 0.00 | 0.000 ± 0.000 | 0.125 ± 0.051 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| cross-entropy, all training data | 0.1 | 0.938 ± 0.000 | 0.939 ± 0.011 | 16.15 ± 0.19 | 0.000 ± 0.000 | 0.125 ± 0.051 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| cross-entropy, all training data | 0.2 | 0.917 ± 0.029 | 0.750 ± 0.043 | 12.90 ± 0.74 | 0.000 ± 0.000 | 0.125 ± 0.051 | 0.904 ± 0.007 | 0.824 ± 0.023 | 1.000 ± 0.000 |
| conformal training, learned threshold, 8,000 / 2,000 split | 0.05 | 1.000 ± 0.000 | 1.000 ± 0.000 | 17.19 ± 0.00 | 0.000 ± 0.000 | 0.083 ± 0.029 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| conformal training, learned threshold, 8,000 / 2,000 split | 0.1 | 0.979 ± 0.029 | 0.940 ± 0.040 | 16.15 ± 0.69 | 0.000 ± 0.000 | 0.083 ± 0.029 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| conformal training, learned threshold, 8,000 / 2,000 split | 0.2 | 0.917 ± 0.029 | 0.813 ± 0.070 | 13.94 ± 1.19 | 0.000 ± 0.000 | 0.083 ± 0.029 | 0.899 ± 0.008 | 0.868 ± 0.022 | 1.000 ± 0.000 |

Threshold at the selected epoch (evaluation discards it and recalibrates):

| Seed | Selected epoch | Training threshold | Exact 0.9 quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- |
| 0 | 0 | 0.536 | 0.933 | -0.397 |
| 1 | 0 | 0.536 | 0.936 | -0.400 |
| 2 | 0 | 0.536 | 0.931 | -0.395 |

Best validation relative set size at α = 0.1 per swept value, over the other settings:

- **gamma:** 0.02 → 1.000, 0.05 → 1.000
- **lam:** 0.5 → 1.000, 2 → 1.000
- **lr:** 0.001 → 1.000
- **tau:** 0.1 → 1.000

## qwen3_emb8b

Selected of 4 runs: gamma 0.02, lam 0.5, lr 0.001, tau 0.1 (layer 9, input 4096, encoder width 64).

| Arm | α | Test coverage | Test rel. size | Test size | Empty | Top-1 | External (recal.) coverage | External rel. size | External zero-shot coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy, all training data | 0.05 | 1.000 ± 0.000 | 1.000 ± 0.000 | 17.19 ± 0.00 | 0.000 ± 0.000 | 0.083 ± 0.029 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| cross-entropy, all training data | 0.1 | 0.938 ± 0.000 | 0.899 ± 0.032 | 15.46 ± 0.54 | 0.000 ± 0.000 | 0.083 ± 0.029 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| cross-entropy, all training data | 0.2 | 0.917 ± 0.029 | 0.732 ± 0.076 | 12.60 ± 1.28 | 0.000 ± 0.000 | 0.083 ± 0.029 | 0.905 ± 0.008 | 0.803 ± 0.020 | 0.979 ± 0.029 |
| conformal training, learned threshold, 8,000 / 2,000 split | 0.05 | 1.000 ± 0.000 | 1.000 ± 0.000 | 17.19 ± 0.00 | 0.000 ± 0.000 | 0.042 ± 0.029 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| conformal training, learned threshold, 8,000 / 2,000 split | 0.1 | 0.958 ± 0.029 | 0.893 ± 0.099 | 15.33 ± 1.70 | 0.000 ± 0.000 | 0.042 ± 0.029 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| conformal training, learned threshold, 8,000 / 2,000 split | 0.2 | 0.812 ± 0.135 | 0.683 ± 0.079 | 11.73 ± 1.35 | 0.000 ± 0.000 | 0.042 ± 0.029 | 0.895 ± 0.002 | 0.833 ± 0.023 | 0.979 ± 0.029 |

Threshold at the selected epoch (evaluation discards it and recalibrates):

| Seed | Selected epoch | Training threshold | Exact 0.9 quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- |
| 0 | 0 | 0.536 | 0.934 | -0.398 |
| 1 | 0 | 0.536 | 0.940 | -0.404 |
| 2 | 0 | 0.536 | 0.937 | -0.401 |

Best validation relative set size at α = 0.1 per swept value, over the other settings:

- **gamma:** 0.02 → 1.000, 0.05 → 1.000
- **lam:** 0.5 → 1.000, 2 → 1.000
- **lr:** 0.001 → 1.000
- **tau:** 0.1 → 1.000
