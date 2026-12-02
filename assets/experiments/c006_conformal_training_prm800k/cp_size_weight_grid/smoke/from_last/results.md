# cp_size_weight_grid on PRM800K, start from the last checkpoint

Every run starts from the last epoch (12) of the cross-entropy run of the same scorer (cp_ce_converged, `assets/experiments/c006_conformal_training_prm800k/cp_size_weight_grid/smoke/ce_start`) and trains for 12 more epochs with a fresh AdamW state (2 warm-up epochs), seed 0, batch 8, on all training traces (train_cls, train_size), with the optimiser settings of its scorer (per-step MLP: learning rate 0.001, constant schedule, weight decay 0.5, input dropout 0.3; 1-layer Transformer: learning rate 0.001, constant schedule, weight decay 0.5, input dropout 0.3). Fine-tunes: cross-entropy + weight × mean soft relative set size; the control continues with cross-entropy alone. Every run is trained and evaluated at its own α. Epochs count from 1 from the start of the fine-tune. Test: calibrated on the calibration split, evaluated on the test split. The baseline is the cross-entropy run the fine-tunes start from, evaluated from its saved logits at its epoch of lowest validation cross-entropy and at its last epoch.

**Selection.** The selected epoch of a fine-tune is the one with the lowest validation soft set size of its own set-size loss (same space and temperature as in training), at the threshold calibrated on validation at the run's α with the two-fold protocol of the validation set size: the validation split is cut into the same two fixed halves, the threshold is calibrated on one half (split conformal), the soft size is taken on the other, both ways, and the two are averaged. The training threshold is not used: on a model that fits its training traces it is far too small for held-out traces. The control's headline epoch is the one with the lowest validation cross-entropy; beside it, for each loss, the control at the epoch with the lowest validation soft size of that loss (same protocol), so every fine-tune has a like-for-like control (*vs like-for-like control*). Secondary checkpoints of every run: lowest validation cross-entropy, lowest calibrated validation relative set size at α, last epoch. In the headline, the weight per loss and threshold method is chosen by the calibrated real validation relative set size of the selected checkpoint (the soft losses are not comparable across losses), and for the last-epoch columns by that of the last epoch; every weight is in the full tables and the figures. Differences are test relative set size minus that of the comparison (negative = smaller sets). *Soft size of its loss at the test threshold* is the run's own set-size loss at the calibrated test threshold, beside the real test relative set size.

**Intervals.** Several traces share a problem, so intervals come from a bootstrap over problems, not traces: 200 resamples of the 3 test problems (9 traces), threshold calibrated once on the whole calibration split; seed fixed, the same resamples for every checkpoint (paired). Coverage intervals are 95% percentile intervals; the intervals of the differences against a control are paired (the same resampled problems for both checkpoints). The point values are those of the whole calibration and test splits. Differences against the baseline have no interval.

## α = 0.1 (target coverage 0.9), per-step MLP, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 4 / 12 | 1.000 | 0.636 | | | | 1.000 [1.000, 1.000] | | 0.922 | | | 1.000 [1.000, 1.000] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 6 | 1.000 | 0.840 | | | +0.204 | 0.889 [0.667, 1.000] | | 0.821 | | -0.101 | 1.000 [1.000, 1.000] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 6 | 1.000 | 0.840 | | | +0.204 | 0.889 [0.667, 1.000] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 1 | 1.000 | 0.877 | | | +0.241 | 1.000 [1.000, 1.000] | | | | | |
| log-probability, τ 0.5, learned threshold | 0.5 | 12 | 1.000 | 0.691 | -0.149 [-0.247, +0.000] | -0.149 [-0.247, +0.000] | +0.055 | 0.889 [0.667, 1.000] | 0.5 | 0.691 | -0.130 [-0.167, +0.000] | -0.231 | 0.889 [0.667, 1.000] |
| probability, τ 1, learned threshold | 0.5 | 1 | 1.000 | 0.883 | +0.006 [+0.000, +0.010] | +0.042 [+0.000, +0.108] | +0.246 | 1.000 [1.000, 1.000] | 0.5 | 0.682 | -0.139 [-0.167, +0.000] | -0.240 | 0.889 [0.667, 1.000] |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 5 | 1.000 | 0.976 | +0.136 [+0.084, +0.286] | +0.136 [+0.084, +0.286] | +0.340 | 1.000 [1.000, 1.000] | 0.5 | 0.974 | +0.153 [-0.054, +0.286] | +0.052 | 1.000 [1.000, 1.000] |
| probability, τ 1, in-batch quantile | 0.5 | 1 | 1.000 | 0.910 | +0.033 [+0.000, +0.045] | +0.070 [+0.000, +0.132] | +0.274 | 1.000 [1.000, 1.000] | 0.5 | 0.932 | +0.111 [-0.156, +0.250] | +0.010 | 1.000 [1.000, 1.000] |

### α = 0.1 (target coverage 0.9), per-step MLP, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 6 / 6 / 1 / 12 | 0.978 | 1.000 | 0.840 | 0.840 | 0.877 | 0.821 | | | 0.889 | 1.000 | 0.444 | 0.556 | 0.667 | 0.778 | 0.889 | | 0.821 |
| control, selected by the validation soft size of probability, τ 1 | | 1 / 6 / 1 / 12 | 1.000 | 1.000 | 0.877 | 0.840 | 0.877 | 0.821 | | | 1.000 | 1.000 | 0.444 | 0.556 | 0.556 | 0.556 | 0.889 | | 0.821 |
| log-probability, τ 0.5, learned threshold | 0.5 | 12 / 1 / 1 / 12 | 0.984 | 1.000 | 0.691 | 0.883 | 0.883 | 0.691 | -0.149 | -0.130 | 0.889 | 0.889 | 0.444 | 0.444 | 0.556 | 0.667 | 0.889 | 0.689 | 0.691 |
| log-probability, τ 0.5, learned threshold | 2 | 12 / 1 / 1 / 12 | 0.988 | 1.000 | 0.682 | 0.883 | 0.883 | 0.682 | -0.158 | -0.139 | 0.889 | 0.889 | 0.444 | 0.444 | 0.556 | 0.667 | 0.889 | 0.683 | 0.682 |
| probability, τ 1, learned threshold | 0.5 | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.883 | 0.883 | 0.883 | 0.682 | +0.006 | -0.139 | 1.000 | 0.889 | 0.444 | 0.444 | 0.556 | 0.667 | 0.889 | 0.518 | 0.682 |
| probability, τ 1, learned threshold | 2 | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.883 | 0.883 | 0.883 | 0.682 | +0.006 | -0.139 | 1.000 | 0.889 | 0.444 | 0.444 | 0.556 | 0.667 | 0.889 | 0.518 | 0.682 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 5 / 9 / 1 / 12 | 1.000 | 1.000 | 0.976 | 0.855 | 0.916 | 0.974 | +0.136 | +0.153 | 1.000 | 1.000 | 0.333 | 0.000 | 0.556 | 0.667 | 0.778 | 0.963 | 0.974 |
| log-probability, τ 0.5, in-batch quantile | 2 | 11 / 8 / 1 / 12 | 1.000 | 1.000 | 0.950 | 0.853 | 0.916 | 0.950 | +0.110 | +0.129 | 1.000 | 1.000 | 0.000 | 0.000 | 0.333 | 0.778 | 1.000 | 0.946 | 0.950 |
| probability, τ 1, in-batch quantile | 0.5 | 1 / 8 / 1 / 12 | 1.000 | 1.000 | 0.910 | 0.895 | 0.910 | 0.932 | +0.033 | +0.111 | 1.000 | 1.000 | 0.556 | 0.000 | 0.556 | 0.667 | 0.889 | 0.518 | 0.932 |
| probability, τ 1, in-batch quantile | 2 | 1 / 7 / 1 / 12 | 1.000 | 1.000 | 0.902 | 0.562 | 0.902 | 0.708 | +0.025 | -0.113 | 1.000 | 1.000 | 0.444 | 0.222 | 0.556 | 0.667 | 0.889 | 0.518 | 0.708 |

## α = 0.1 (target coverage 0.9), 1-layer Transformer, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 2 / 12 | 1.000 | 0.722 | | | | 1.000 [1.000, 1.000] | | 0.941 | | | 1.000 [1.000, 1.000] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 2 | 1.000 | 0.971 | | | +0.248 | 1.000 [1.000, 1.000] | | 1.000 | | +0.059 | 1.000 [1.000, 1.000] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 12 | 1.000 | 1.000 | | | +0.278 | 1.000 [1.000, 1.000] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 1 | 1.000 | 0.949 | | | +0.227 | 1.000 [1.000, 1.000] | | | | | |
| log-probability, τ 0.5, learned threshold | 0.5 | 12 | 1.000 | 0.954 | -0.046 [-0.143, +0.000] | -0.017 [-0.071, +0.020] | +0.231 | 1.000 [1.000, 1.000] | 0.5 | 0.954 | -0.046 [-0.143, +0.000] | +0.012 | 1.000 [1.000, 1.000] |
| probability, τ 1, learned threshold | 0.5 | 1 | 1.000 | 0.928 | -0.021 [-0.143, +0.000] | -0.043 [-0.214, -0.020] | +0.206 | 1.000 [1.000, 1.000] | 0.5 | 0.954 | -0.046 [-0.143, +0.000] | +0.012 | 1.000 [1.000, 1.000] |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 11 | 1.000 | 0.862 | -0.138 [-0.571, -0.015] | -0.109 [-0.500, +0.005] | +0.139 | 1.000 [1.000, 1.000] | 0.5 | 0.888 | -0.112 [-0.500, +0.000] | -0.053 | 1.000 [1.000, 1.000] |
| probability, τ 1, in-batch quantile | 0.5 | 1 | 1.000 | 0.944 | -0.006 [-0.010, +0.000] | -0.027 [-0.071, -0.020] | +0.221 | 1.000 [1.000, 1.000] | 0.5 | 0.958 | -0.042 [-0.286, +0.000] | +0.017 | 1.000 [1.000, 1.000] |

### α = 0.1 (target coverage 0.9), 1-layer Transformer, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 12 / 2 / 1 / 12 | 0.999 | 1.000 | 1.000 | 0.971 | 0.949 | 1.000 | | | 1.000 | 1.000 | 0.111 | 0.111 | 0.444 | 0.556 | 0.778 | | 1.000 |
| control, selected by the validation soft size of probability, τ 1 | | 1 / 2 / 1 / 12 | 1.000 | 1.000 | 0.949 | 0.971 | 0.949 | 1.000 | | | 1.000 | 1.000 | 0.111 | 0.111 | 0.333 | 0.667 | 1.000 | | 1.000 |
| log-probability, τ 0.5, learned threshold | 0.5 | 12 / 2 / 1 / 12 | 1.000 | 1.000 | 0.954 | 0.949 | 0.928 | 0.954 | -0.046 | -0.046 | 1.000 | 1.000 | 0.444 | 0.444 | 0.778 | 0.778 | 1.000 | 0.947 | 0.954 |
| log-probability, τ 0.5, learned threshold | 2 | 12 / 2 / 1 / 12 | 1.000 | 1.000 | 0.948 | 0.949 | 0.928 | 0.948 | -0.052 | -0.052 | 1.000 | 1.000 | 0.444 | 0.444 | 0.778 | 0.778 | 1.000 | 0.941 | 0.948 |
| probability, τ 1, learned threshold | 0.5 | 1 / 2 / 1 / 12 | 1.000 | 1.000 | 0.928 | 0.949 | 0.928 | 0.954 | -0.021 | -0.046 | 1.000 | 1.000 | 0.111 | 0.444 | 0.444 | 0.778 | 1.000 | 0.518 | 0.954 |
| probability, τ 1, learned threshold | 2 | 1 / 2 / 1 / 12 | 1.000 | 1.000 | 0.928 | 0.949 | 0.928 | 0.954 | -0.021 | -0.046 | 1.000 | 1.000 | 0.111 | 0.444 | 0.444 | 0.778 | 1.000 | 0.518 | 0.954 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 11 / 9 / 1 / 12 | 1.000 | 1.000 | 0.862 | 0.863 | 0.949 | 0.888 | -0.138 | -0.112 | 1.000 | 1.000 | 0.000 | 0.000 | 0.333 | 0.444 | 0.778 | 0.866 | 0.888 |
| log-probability, τ 0.5, in-batch quantile | 2 | 12 / 7 / 1 / 12 | 1.000 | 1.000 | 0.948 | 0.992 | 0.949 | 0.948 | -0.052 | -0.052 | 1.000 | 1.000 | 0.111 | 0.111 | 0.444 | 0.556 | 0.889 | 0.944 | 0.948 |
| probability, τ 1, in-batch quantile | 0.5 | 1 / 7 / 1 / 12 | 1.000 | 1.000 | 0.944 | 0.955 | 0.944 | 0.958 | -0.006 | -0.042 | 1.000 | 1.000 | 0.111 | 0.000 | 0.444 | 0.889 | 0.889 | 0.518 | 0.958 |
| probability, τ 1, in-batch quantile | 2 | 1 / 2 / 1 / 12 | 1.000 | 1.000 | 0.922 | 0.955 | 0.922 | 0.857 | -0.027 | -0.143 | 1.000 | 1.000 | 0.111 | 0.444 | 0.444 | 0.778 | 1.000 | 0.518 | 0.857 |

## α = 0.2 (target coverage 0.8), per-step MLP, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 4 / 12 | 0.622 | 0.547 | | | | 1.000 [1.000, 1.000] | | 0.695 | | | 0.889 [0.667, 1.000] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 6 | 0.785 | 0.526 | | | -0.020 | 0.889 [0.667, 1.000] | | 0.376 | | -0.319 | 0.667 [0.000, 1.000] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 10 | 0.770 | 0.482 | | | -0.064 | 0.667 [0.000, 1.000] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 12 | 0.804 | 0.376 | | | -0.171 | 0.667 [0.000, 1.000] | | | | | |
| log-probability, τ 0.5, learned threshold | 2 | 12 | 0.713 | 0.232 | -0.250 [-0.368, -0.186] | -0.294 [-0.323, -0.214] | -0.314 | 0.667 [0.000, 1.000] | 2 | 0.232 | -0.143 [-0.232, +0.000] | -0.462 | 0.667 [0.000, 1.000] |
| probability, τ 1, learned threshold | 2 | 3 | 0.775 | 0.393 | +0.017 [-0.024, +0.071] | -0.133 [-0.143, -0.114] | -0.154 | 0.667 [0.000, 1.000] | 0.5 | 0.283 | -0.093 [-0.232, +0.214] | -0.411 | 0.667 [0.000, 1.000] |
| log-probability, τ 0.5, in-batch quantile | 2 | 6 | 0.755 | 0.351 | -0.131 [-0.216, +0.000] | -0.175 [-0.213, +0.000] | -0.196 | 0.778 [0.333, 1.000] | 0.5 | 0.648 | +0.273 [+0.108, +0.383] | -0.046 | 0.889 [0.800, 1.000] |
| probability, τ 1, in-batch quantile | 0.5 | 6 | 0.730 | 0.335 | -0.041 [-0.115, +0.143] | -0.191 [-0.207, -0.071] | -0.212 | 0.778 [0.333, 1.000] | 2 | 0.482 | +0.106 [-0.018, +0.174] | -0.212 | 0.889 [0.667, 1.000] |

### α = 0.2 (target coverage 0.8), per-step MLP, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 10 / 6 / 8 / 12 | 0.753 | 0.770 | 0.482 | 0.526 | 0.419 | 0.376 | | | 0.667 | 0.667 | 0.556 | 0.556 | 0.667 | 0.667 | 0.778 | | 0.376 |
| control, selected by the validation soft size of probability, τ 1 | | 12 / 6 / 8 / 12 | 0.514 | 0.804 | 0.376 | 0.526 | 0.419 | 0.376 | | | 0.667 | 0.667 | 0.556 | 0.556 | 0.667 | 0.667 | 0.889 | | 0.376 |
| log-probability, τ 0.5, learned threshold | 0.5 | 9 / 1 / 9 / 12 | 0.719 | 0.719 | 0.252 | 0.550 | 0.252 | 0.275 | -0.230 | -0.101 | 0.556 | 0.667 | 0.444 | 0.444 | 0.444 | 0.556 | 0.889 | 0.284 | 0.275 |
| log-probability, τ 0.5, learned threshold | 2 | 12 / 1 / 9 / 12 | 0.709 | 0.713 | 0.232 | 0.550 | 0.252 | 0.232 | -0.250 | -0.143 | 0.667 | 0.667 | 0.444 | 0.444 | 0.556 | 0.667 | 0.889 | 0.254 | 0.232 |
| probability, τ 1, learned threshold | 0.5 | 3 / 1 / 11 / 12 | 0.514 | 0.778 | 0.393 | 0.550 | 0.245 | 0.283 | +0.017 | -0.093 | 0.667 | 0.667 | 0.444 | 0.444 | 0.556 | 0.556 | 0.889 | 0.516 | 0.283 |
| probability, τ 1, learned threshold | 2 | 3 / 1 / 9 / 12 | 0.514 | 0.775 | 0.393 | 0.550 | 0.252 | 0.283 | +0.017 | -0.093 | 0.667 | 0.667 | 0.444 | 0.444 | 0.556 | 0.556 | 0.889 | 0.516 | 0.283 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 6 / 9 / 6 / 12 | 0.770 | 0.772 | 0.618 | 0.672 | 0.618 | 0.648 | +0.136 | +0.273 | 0.778 | 0.889 | 0.333 | 0.000 | 0.556 | 0.667 | 0.889 | 0.643 | 0.648 |
| log-probability, τ 0.5, in-batch quantile | 2 | 6 / 8 / 6 / 12 | 0.722 | 0.755 | 0.351 | 0.270 | 0.351 | 0.534 | -0.131 | +0.158 | 0.778 | 0.889 | 0.444 | 0.000 | 0.556 | 0.667 | 0.778 | 0.528 | 0.534 |
| probability, τ 1, in-batch quantile | 0.5 | 6 / 8 / 6 / 12 | 0.514 | 0.730 | 0.335 | 0.218 | 0.335 | 0.445 | -0.041 | +0.070 | 0.778 | 0.889 | 0.444 | 0.000 | 0.556 | 0.667 | 0.778 | 0.516 | 0.445 |
| probability, τ 1, in-batch quantile | 2 | 12 / 7 / 3 / 12 | 0.514 | 0.900 | 0.482 | 0.199 | 0.485 | 0.482 | +0.106 | +0.106 | 0.889 | 0.889 | 0.222 | 0.222 | 0.667 | 1.000 | 1.000 | 0.518 | 0.482 |

## α = 0.2 (target coverage 0.8), 1-layer Transformer, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 2 / 12 | 0.729 | 0.664 | | | | 1.000 [1.000, 1.000] | | 0.811 | | | 1.000 [1.000, 1.000] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 2 | 0.764 | 0.586 | | | -0.079 | 1.000 [1.000, 1.000] | | 0.639 | | -0.172 | 0.889 [0.800, 1.000] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 1 | 0.754 | 0.756 | | | +0.092 | 1.000 [1.000, 1.000] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 2 | 0.764 | 0.586 | | | -0.079 | 1.000 [1.000, 1.000] | | | | | |
| log-probability, τ 0.5, learned threshold | 0.5 | 2 | 0.724 | 0.609 | -0.147 [-0.174, +0.000] | +0.024 [+0.000, +0.041] | -0.055 | 1.000 [1.000, 1.000] | 0.5 | 0.303 | -0.336 [-0.494, +0.071] | -0.508 | 0.667 [0.333, 1.000] |
| probability, τ 1, learned threshold | 0.5 | 1 | 0.753 | 0.811 | +0.226 [+0.071, +0.263] | +0.226 [+0.071, +0.263] | +0.147 | 1.000 [1.000, 1.000] | 0.5 | 0.309 | -0.330 [-0.484, +0.071] | -0.502 | 0.667 [0.333, 1.000] |
| log-probability, τ 0.5, in-batch quantile | 2 | 2 | 0.695 | 0.707 | -0.049 [-0.121, +0.000] | +0.122 [+0.000, +0.176] | +0.043 | 1.000 [1.000, 1.000] | 0.5 | 0.760 | +0.121 [+0.071, +0.129] | -0.051 | 0.889 [0.667, 1.000] |
| probability, τ 1, in-batch quantile | 0.5 | 1 | 0.723 | 0.770 | +0.185 [+0.000, +0.217] | +0.185 [+0.000, +0.217] | +0.106 | 1.000 [1.000, 1.000] | 0.5 | 0.531 | -0.107 [-0.153, +0.071] | -0.280 | 0.778 [0.667, 1.000] |

### α = 0.2 (target coverage 0.8), 1-layer Transformer, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 1 / 2 / 3 / 12 | 0.722 | 0.754 | 0.756 | 0.586 | 0.487 | 0.639 | | | 1.000 | 0.889 | 0.111 | 0.111 | 0.333 | 0.667 | 1.000 | | 0.639 |
| control, selected by the validation soft size of probability, τ 1 | | 2 / 2 / 3 / 12 | 0.513 | 0.764 | 0.586 | 0.586 | 0.487 | 0.639 | | | 1.000 | 0.889 | 0.222 | 0.111 | 0.667 | 0.778 | 1.000 | | 0.639 |
| log-probability, τ 0.5, learned threshold | 0.5 | 2 / 2 / 2 / 12 | 0.702 | 0.724 | 0.609 | 0.609 | 0.609 | 0.303 | -0.147 | -0.336 | 1.000 | 0.667 | 0.111 | 0.444 | 0.444 | 0.778 | 0.889 | 0.308 | 0.303 |
| log-probability, τ 0.5, learned threshold | 2 | 1 / 2 / 2 / 12 | 0.706 | 0.751 | 0.837 | 0.609 | 0.609 | 0.303 | +0.081 | -0.336 | 1.000 | 0.667 | 0.111 | 0.444 | 0.444 | 0.778 | 1.000 | 0.299 | 0.303 |
| probability, τ 1, learned threshold | 0.5 | 1 / 2 / 2 / 12 | 0.513 | 0.753 | 0.811 | 0.609 | 0.609 | 0.309 | +0.226 | -0.330 | 1.000 | 0.667 | 0.111 | 0.444 | 0.444 | 0.778 | 1.000 | 0.515 | 0.309 |
| probability, τ 1, learned threshold | 2 | 1 / 2 / 2 / 12 | 0.513 | 0.753 | 0.811 | 0.609 | 0.609 | 0.309 | +0.226 | -0.330 | 1.000 | 0.667 | 0.111 | 0.444 | 0.444 | 0.778 | 1.000 | 0.515 | 0.309 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 1 / 9 / 2 / 12 | 0.679 | 0.713 | 0.749 | 0.806 | 0.704 | 0.760 | -0.007 | +0.121 | 1.000 | 0.889 | 0.111 | 0.000 | 0.667 | 0.889 | 0.889 | 0.741 | 0.760 |
| log-probability, τ 0.5, in-batch quantile | 2 | 2 / 7 / 2 / 12 | 0.677 | 0.695 | 0.707 | 0.370 | 0.707 | 0.604 | -0.049 | -0.034 | 1.000 | 0.889 | 0.111 | 0.111 | 0.556 | 0.667 | 1.000 | 0.603 | 0.604 |
| probability, τ 1, in-batch quantile | 0.5 | 1 / 7 / 2 / 12 | 0.513 | 0.723 | 0.770 | 0.287 | 0.698 | 0.531 | +0.185 | -0.107 | 1.000 | 0.778 | 0.111 | 0.000 | 0.444 | 0.889 | 0.889 | 0.517 | 0.531 |
| probability, τ 1, in-batch quantile | 2 | 1 / 2 / 1 / 12 | 0.513 | 0.734 | 0.784 | 0.629 | 0.784 | 0.448 | +0.199 | -0.191 | 1.000 | 0.889 | 0.111 | 0.444 | 0.444 | 0.778 | 1.000 | 0.517 | 0.448 |

## Convergence

36 of 36 runs have a training loss that does not meet the 1% rule (relative change of the mean of the last 10% of epochs against the 10% before); the absolute change is given beside it, since a loss near zero can fail the relative rule on noise alone.

| Scorer | α | Arm | Weight | Epochs | Cls: first N | Cls: stays from N | Cls: rel. change, last 10% | Cls: abs. change, last 10% | Cls: converged (1% rule) | Size: first N | Size: stays from N | Size: rel. change, last 10% | Size: abs. change, last 10% | Size: converged (1% rule) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 0.1 | cross-entropy continued (control) |  | 12 | never | never | 119.61% | +0.0113 | **no** | not trained | | | |  |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 0.5 | 12 | never | never | 17.93% | +0.0079 | **no** | never | never | 2.58% | -0.0010 | **no** |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 2 | 12 | never | never | 2.89% | +0.0012 | **no** | never | never | 2.04% | -0.0008 | **no** |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 0.5 | 12 | never | never | 17.88% | +0.0082 | **no** | 10 | 12 | 0.54% | -0.0017 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 2 | 12 | never | never | 17.99% | +0.0081 | **no** | 10 | 12 | 0.54% | -0.0017 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | never | never | 173.03% | +0.0896 | **no** | 10 | never | 12.93% | -0.0065 | **no** |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 2 | 12 | never | never | 81.65% | -0.0254 | **no** | never | never | 20.16% | -0.0087 | **no** |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 0.5 | 12 | never | never | 94.24% | -0.0662 | **no** | never | never | 11.39% | -0.0370 | **no** |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 2 | 12 | never | never | 53.24% | +0.0174 | **no** | never | never | 9.13% | -0.0298 | **no** |
| per-step MLP | 0.2 | cross-entropy continued (control) |  | 12 | never | never | 119.61% | +0.0113 | **no** | not trained | | | |  |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 0.5 | 12 | never | never | 17.98% | +0.0079 | **no** | never | never | 3.49% | -0.0013 | **no** |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 2 | 12 | never | never | 3.38% | +0.0014 | **no** | never | never | 1.59% | -0.0006 | **no** |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 0.5 | 12 | never | never | 17.90% | +0.0082 | **no** | 11 | never | 1.01% | -0.0031 | **no** |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 2 | 12 | never | never | 18.07% | +0.0082 | **no** | 11 | never | 1.01% | -0.0031 | **no** |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | never | never | 173.03% | +0.0896 | **no** | 10 | never | 12.93% | -0.0065 | **no** |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 2 | 12 | never | never | 81.65% | -0.0254 | **no** | never | never | 20.16% | -0.0087 | **no** |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 0.5 | 12 | never | never | 94.24% | -0.0662 | **no** | never | never | 11.39% | -0.0370 | **no** |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 2 | 12 | never | never | 53.24% | +0.0174 | **no** | never | never | 9.13% | -0.0298 | **no** |
| 1-layer Transformer | 0.1 | cross-entropy continued (control) |  | 12 | never | never | 59.94% | +0.0008 | **no** | not trained | | | |  |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 0.5 | 12 | never | never | 30.11% | -0.0057 | **no** | 12 | 12 | 0.90% | -0.0003 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 2 | 12 | never | never | 15.82% | -0.0031 | **no** | 12 | 12 | 0.09% | -0.0000 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 0.5 | 12 | never | never | 33.87% | -0.0063 | **no** | 10 | 10 | 0.24% | -0.0007 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 2 | 12 | never | never | 32.82% | -0.0062 | **no** | 10 | 10 | 0.24% | -0.0007 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | never | never | 47.58% | -0.0105 | **no** | never | never | 12.60% | +0.0046 | **no** |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 2 | 12 | never | never | 53.64% | -0.0028 | **no** | never | never | 5.22% | -0.0019 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 0.5 | 12 | never | never | 56.62% | -0.0030 | **no** | never | never | 2.34% | -0.0069 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 2 | 12 | never | never | 67.69% | +0.0061 | **no** | never | never | 4.02% | -0.0124 | **no** |
| 1-layer Transformer | 0.2 | cross-entropy continued (control) |  | 12 | never | never | 59.94% | +0.0008 | **no** | not trained | | | |  |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 0.5 | 12 | never | never | 30.10% | -0.0057 | **no** | 12 | 12 | 0.18% | -0.0001 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 2 | 12 | never | never | 15.72% | -0.0031 | **no** | 12 | 12 | 0.06% | +0.0000 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 0.5 | 12 | never | never | 33.87% | -0.0063 | **no** | 10 | 10 | 0.42% | -0.0012 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 2 | 12 | never | never | 32.84% | -0.0062 | **no** | 10 | 10 | 0.42% | -0.0012 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | never | never | 47.58% | -0.0105 | **no** | never | never | 12.60% | +0.0046 | **no** |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 2 | 12 | never | never | 53.64% | -0.0028 | **no** | never | never | 5.22% | -0.0019 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 0.5 | 12 | never | never | 56.62% | -0.0030 | **no** | never | never | 2.34% | -0.0069 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 2 | 12 | never | never | 67.69% | +0.0061 | **no** | never | never | 4.02% | -0.0124 | **no** |

## Figures

- `plots/weights_test_size_soft.png`
- `plots/weights_test_size_last.png`
- `plots/weights_val_size_soft.png`
- `plots/weights_val_size_last.png`
- `plots/weights_test_coverage_soft.png`
- `plots/weights_test_coverage_last.png`
- `plots/weights_test_top1_soft.png`
- `plots/weights_test_top1_last.png`
- `plots/curves/mlp_learned_logprob_tau0.5.png`
- `plots/curves/mlp_learned_prob_tau1.png`
- `plots/curves/mlp_inbatch_logprob_tau0.5.png`
- `plots/curves/mlp_inbatch_prob_tau1.png`
- `plots/curves/transformer_learned_logprob_tau0.5.png`
- `plots/curves/transformer_learned_prob_tau1.png`
- `plots/curves/transformer_inbatch_logprob_tau0.5.png`
- `plots/curves/transformer_inbatch_prob_tau1.png`
