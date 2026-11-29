## qwen3_5_9b

Selected of 2 runs: lam 0.5, lr 0.001, tau 0.1 (layer 8, input 4096, encoder width 64).

| Arm | α | Test coverage | Test rel. size | Test size | Empty | Top-1 | External (recal.) coverage | External rel. size | External zero-shot coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy, all training data | 0.05 | 1.000 ± 0.000 | 1.000 ± 0.000 | 17.19 ± 0.00 | 0.000 ± 0.000 | 0.125 ± 0.051 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| cross-entropy, all training data | 0.1 | 0.938 ± 0.000 | 0.939 ± 0.011 | 16.15 ± 0.19 | 0.000 ± 0.000 | 0.125 ± 0.051 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| cross-entropy, all training data | 0.2 | 0.917 ± 0.029 | 0.750 ± 0.043 | 12.90 ± 0.74 | 0.000 ± 0.000 | 0.125 ± 0.051 | 0.904 ± 0.007 | 0.824 ± 0.023 | 1.000 ± 0.000 |
| conformal training, in-batch quantile, all training data | 0.05 | 1.000 ± 0.000 | 1.000 ± 0.000 | 17.19 ± 0.00 | 0.000 ± 0.000 | 0.125 ± 0.051 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| conformal training, in-batch quantile, all training data | 0.1 | 0.938 ± 0.000 | 0.949 ± 0.036 | 16.31 ± 0.62 | 0.000 ± 0.000 | 0.125 ± 0.051 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| conformal training, in-batch quantile, all training data | 0.2 | 0.854 ± 0.059 | 0.774 ± 0.055 | 13.27 ± 0.95 | 0.000 ± 0.000 | 0.125 ± 0.051 | 0.901 ± 0.005 | 0.822 ± 0.068 | 0.958 ± 0.029 |

Threshold at the selected epoch (evaluation discards it and recalibrates):

| Seed | Selected epoch | Training threshold | Exact 0.9 quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- |
| 0 | 0 | 0.961 | 0.958 | 0.003 |
| 1 | 0 | 0.958 | 0.949 | 0.009 |
| 2 | 0 | 0.957 | 0.937 | 0.019 |

Best validation relative set size at α = 0.1 per swept value, over the other settings:

- **lam:** 0.5 → 1.000, 2 → 1.000
- **lr:** 0.001 → 1.000
- **tau:** 0.1 → 1.000

## qwen3_emb8b

Selected of 2 runs: lam 0.5, lr 0.001, tau 0.1 (layer 9, input 4096, encoder width 64).

| Arm | α | Test coverage | Test rel. size | Test size | Empty | Top-1 | External (recal.) coverage | External rel. size | External zero-shot coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy, all training data | 0.05 | 1.000 ± 0.000 | 1.000 ± 0.000 | 17.19 ± 0.00 | 0.000 ± 0.000 | 0.083 ± 0.029 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| cross-entropy, all training data | 0.1 | 0.938 ± 0.000 | 0.899 ± 0.032 | 15.46 ± 0.54 | 0.000 ± 0.000 | 0.083 ± 0.029 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| cross-entropy, all training data | 0.2 | 0.917 ± 0.029 | 0.732 ± 0.076 | 12.60 ± 1.28 | 0.000 ± 0.000 | 0.083 ± 0.029 | 0.905 ± 0.008 | 0.803 ± 0.020 | 0.979 ± 0.029 |
| conformal training, in-batch quantile, all training data | 0.05 | 1.000 ± 0.000 | 1.000 ± 0.000 | 17.19 ± 0.00 | 0.000 ± 0.000 | 0.146 ± 0.029 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| conformal training, in-batch quantile, all training data | 0.1 | 0.938 ± 0.000 | 0.956 ± 0.025 | 16.42 ± 0.43 | 0.000 ± 0.000 | 0.146 ± 0.029 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| conformal training, in-batch quantile, all training data | 0.2 | 0.812 ± 0.051 | 0.726 ± 0.063 | 12.44 ± 1.07 | 0.000 ± 0.000 | 0.146 ± 0.029 | 0.903 ± 0.007 | 0.816 ± 0.069 | 0.979 ± 0.029 |

Threshold at the selected epoch (evaluation discards it and recalibrates):

| Seed | Selected epoch | Training threshold | Exact 0.9 quantile, labelled training split | Gap |
| --- | --- | --- | --- | --- |
| 0 | 0 | 0.958 | 0.958 | 0.000 |
| 1 | 0 | 0.959 | 0.955 | 0.004 |
| 2 | 0 | 0.959 | 0.941 | 0.017 |

Best validation relative set size at α = 0.1 per swept value, over the other settings:

- **lam:** 0.5 → 1.000, 2 → 1.000
- **lr:** 0.001 → 1.000
- **tau:** 0.1 → 1.000
