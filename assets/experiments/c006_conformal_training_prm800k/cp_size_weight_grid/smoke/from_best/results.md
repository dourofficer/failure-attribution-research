# cp_size_weight_grid on PRM800K, start from the best checkpoint

Every run starts from the epoch of lowest validation cross-entropy of the cross-entropy run of the same scorer (the same checkpoint for every α) (cp_ce_converged, `assets/experiments/c006_conformal_training_prm800k/cp_size_weight_grid/smoke/ce_start`) and trains for 12 more epochs with a fresh AdamW state (2 warm-up epochs), seed 0, batch 8, on all training traces (train_cls, train_size), with the optimiser settings of its scorer (per-step MLP: learning rate 0.001, constant schedule, weight decay 0.5, input dropout 0.3; 1-layer Transformer: learning rate 0.001, constant schedule, weight decay 0.5, input dropout 0.3). Fine-tunes: cross-entropy + weight × mean soft relative set size; the control continues with cross-entropy alone. Every run is trained and evaluated at its own α. Epochs count from 1 from the start of the fine-tune. Test: calibrated on the calibration split, evaluated on the test split. The baseline is the cross-entropy run the fine-tunes start from, evaluated from its saved logits at its epoch of lowest validation cross-entropy and at its last epoch.

**Selection.** The selected epoch of a fine-tune is the one with the lowest validation soft set size of its own set-size loss (same space and temperature as in training), at the threshold calibrated on validation at the run's α with the two-fold protocol of the validation set size: the validation split is cut into the same two fixed halves, the threshold is calibrated on one half (split conformal), the soft size is taken on the other, both ways, and the two are averaged. The training threshold is not used: on a model that fits its training traces it is far too small for held-out traces. The control's headline epoch is the one with the lowest validation cross-entropy; beside it, for each loss, the control at the epoch with the lowest validation soft size of that loss (same protocol), so every fine-tune has a like-for-like control (*vs like-for-like control*). Secondary checkpoints of every run: lowest validation cross-entropy, lowest calibrated validation relative set size at α, last epoch. In the headline, the weight per loss and threshold method is chosen by the calibrated real validation relative set size of the selected checkpoint (the soft losses are not comparable across losses), and for the last-epoch columns by that of the last epoch; every weight is in the full tables and the figures. Differences are test relative set size minus that of the comparison (negative = smaller sets). *Soft size of its loss at the test threshold* is the run's own set-size loss at the calibrated test threshold, beside the real test relative set size.

**Intervals.** Several traces share a problem, so intervals come from a bootstrap over problems, not traces: 200 resamples of the 3 test problems (9 traces), threshold calibrated once on the whole calibration split; seed fixed, the same resamples for every checkpoint (paired). Coverage intervals are 95% percentile intervals; the intervals of the differences against a control are paired (the same resampled problems for both checkpoints). The point values are those of the whole calibration and test splits. Differences against the baseline have no interval.

## α = 0.1 (target coverage 0.9), per-step MLP, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 4 / 12 | 1.000 | 0.636 | | | | 1.000 [1.000, 1.000] | | 0.922 | | | 1.000 [1.000, 1.000] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 1 | 1.000 | 0.588 | | | -0.048 | 1.000 [1.000, 1.000] | | 0.992 | | +0.070 | 1.000 [1.000, 1.000] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 12 | 1.000 | 0.992 | | | +0.356 | 1.000 [1.000, 1.000] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 1 | 1.000 | 0.588 | | | -0.048 | 1.000 [1.000, 1.000] | | | | | |
| log-probability, τ 0.5, learned threshold | 0.5 | 12 | 1.000 | 0.884 | -0.108 [-0.286, +0.000] | +0.296 [+0.071, +0.331] | +0.248 | 1.000 [1.000, 1.000] | 0.5 | 0.884 | -0.108 [-0.286, +0.000] | -0.038 | 1.000 [1.000, 1.000] |
| probability, τ 1, learned threshold | 0.5 | 1 | 1.000 | 0.607 | +0.019 [+0.000, +0.033] | +0.019 [+0.000, +0.033] | -0.030 | 1.000 [1.000, 1.000] | 0.5 | 0.830 | -0.162 [-0.286, -0.048] | -0.093 | 1.000 [1.000, 1.000] |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | 1.000 | 1.000 | +0.008 [+0.000, +0.071] | +0.412 [+0.331, +0.457] | +0.364 | 1.000 [1.000, 1.000] | 0.5 | 1.000 | +0.008 [+0.000, +0.071] | +0.078 | 1.000 [1.000, 1.000] |
| probability, τ 1, in-batch quantile | 0.5 | 1 | 1.000 | 0.664 | +0.076 [+0.000, +0.114] | +0.076 [+0.000, +0.114] | +0.028 | 1.000 [1.000, 1.000] | 0.5 | 0.956 | -0.036 [-0.071, +0.000] | +0.034 | 1.000 [1.000, 1.000] |

### α = 0.1 (target coverage 0.9), per-step MLP, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 12 / 1 / 1 / 12 | 1.000 | 1.000 | 0.992 | 0.588 | 0.588 | 0.992 | | | 1.000 | 1.000 | 0.333 | 0.333 | 0.556 | 0.778 | 0.889 | | 0.992 |
| control, selected by the validation soft size of probability, τ 1 | | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.588 | 0.588 | 0.588 | 0.992 | | | 1.000 | 1.000 | 0.556 | 0.333 | 0.667 | 0.889 | 1.000 | | 0.992 |
| log-probability, τ 0.5, learned threshold | 0.5 | 12 / 1 / 1 / 12 | 1.000 | 1.000 | 0.884 | 0.640 | 0.640 | 0.884 | -0.108 | -0.108 | 1.000 | 1.000 | 0.444 | 0.444 | 0.667 | 0.889 | 1.000 | 0.867 | 0.884 |
| log-probability, τ 0.5, learned threshold | 2 | 12 / 1 / 1 / 12 | 1.000 | 1.000 | 0.955 | 0.640 | 0.640 | 0.955 | -0.037 | -0.037 | 1.000 | 1.000 | 0.556 | 0.556 | 0.667 | 0.889 | 1.000 | 0.946 | 0.955 |
| probability, τ 1, learned threshold | 0.5 | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.607 | 0.607 | 0.607 | 0.830 | +0.019 | -0.162 | 1.000 | 1.000 | 0.556 | 0.556 | 0.667 | 0.889 | 1.000 | 0.518 | 0.830 |
| probability, τ 1, learned threshold | 2 | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.607 | 0.607 | 0.607 | 0.830 | +0.019 | -0.162 | 1.000 | 1.000 | 0.556 | 0.556 | 0.667 | 0.889 | 1.000 | 0.518 | 0.830 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 12 / 1 / 1 / 12 | 1.000 | 1.000 | 1.000 | 0.624 | 0.624 | 1.000 | +0.008 | +0.008 | 1.000 | 1.000 | 0.444 | 0.444 | 0.889 | 0.889 | 1.000 | 0.991 | 1.000 |
| log-probability, τ 0.5, in-batch quantile | 2 | 12 / 1 / 1 / 12 | 1.000 | 1.000 | 0.973 | 0.606 | 0.606 | 0.973 | -0.019 | -0.019 | 1.000 | 1.000 | 0.333 | 0.333 | 0.667 | 0.889 | 1.000 | 0.957 | 0.973 |
| probability, τ 1, in-batch quantile | 0.5 | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.664 | 0.664 | 0.664 | 0.956 | +0.076 | -0.036 | 1.000 | 1.000 | 0.444 | 0.333 | 0.778 | 0.889 | 1.000 | 0.518 | 0.956 |
| probability, τ 1, in-batch quantile | 2 | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.655 | 0.655 | 0.655 | 0.951 | +0.067 | -0.041 | 1.000 | 1.000 | 0.444 | 0.556 | 0.778 | 0.889 | 1.000 | 0.518 | 0.951 |

## α = 0.1 (target coverage 0.9), 1-layer Transformer, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 2 / 12 | 1.000 | 0.722 | | | | 1.000 [1.000, 1.000] | | 0.941 | | | 1.000 [1.000, 1.000] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 1 | 1.000 | 0.856 | | | +0.134 | 1.000 [1.000, 1.000] | | 0.966 | | +0.025 | 1.000 [1.000, 1.000] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 12 | 1.000 | 0.966 | | | +0.244 | 1.000 [1.000, 1.000] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 1 | 1.000 | 0.856 | | | +0.134 | 1.000 [1.000, 1.000] | | | | | |
| log-probability, τ 0.5, learned threshold | 0.5 | 10 | 1.000 | 0.934 | -0.033 [-0.071, -0.024] | +0.077 [-0.024, +0.139] | +0.211 | 1.000 [1.000, 1.000] | 0.5 | 0.966 | +0.000 [+0.000, +0.000] | +0.025 | 1.000 [1.000, 1.000] |
| probability, τ 1, learned threshold | 0.5 | 1 | 1.000 | 0.793 | -0.063 [-0.075, +0.000] | -0.063 [-0.075, +0.000] | +0.071 | 1.000 [1.000, 1.000] | 0.5 | 0.966 | +0.000 [+0.000, +0.000] | +0.025 | 1.000 [1.000, 1.000] |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | 1.000 | 0.784 | -0.182 [-0.253, -0.054] | -0.073 [-0.084, -0.054] | +0.061 | 1.000 [1.000, 1.000] | 0.5 | 0.784 | -0.182 [-0.253, -0.054] | -0.158 | 1.000 [1.000, 1.000] |
| probability, τ 1, in-batch quantile | 0.5 | 1 | 1.000 | 0.933 | +0.076 [+0.000, +0.143] | +0.076 [+0.000, +0.143] | +0.210 | 1.000 [1.000, 1.000] | 0.5 | 0.749 | -0.217 [-0.297, -0.084] | -0.193 | 1.000 [1.000, 1.000] |

### α = 0.1 (target coverage 0.9), 1-layer Transformer, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 12 / 1 / 1 / 12 | 1.000 | 1.000 | 0.966 | 0.856 | 0.856 | 0.966 | | | 1.000 | 1.000 | 0.222 | 0.222 | 0.889 | 1.000 | 1.000 | | 0.966 |
| control, selected by the validation soft size of probability, τ 1 | | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.856 | 0.856 | 0.856 | 0.966 | | | 1.000 | 1.000 | 0.222 | 0.222 | 0.444 | 0.667 | 1.000 | | 0.966 |
| log-probability, τ 0.5, learned threshold | 0.5 | 10 / 2 / 1 / 12 | 1.000 | 1.000 | 0.934 | 0.961 | 0.793 | 0.966 | -0.033 | +0.000 | 1.000 | 1.000 | 0.444 | 0.333 | 0.778 | 1.000 | 1.000 | 0.941 | 0.966 |
| log-probability, τ 0.5, learned threshold | 2 | 10 / 2 / 1 / 12 | 1.000 | 1.000 | 0.926 | 0.961 | 0.820 | 0.958 | -0.040 | -0.008 | 1.000 | 1.000 | 0.333 | 0.333 | 0.889 | 1.000 | 1.000 | 0.943 | 0.958 |
| probability, τ 1, learned threshold | 0.5 | 1 / 2 / 1 / 12 | 1.000 | 1.000 | 0.793 | 0.961 | 0.793 | 0.966 | -0.063 | +0.000 | 1.000 | 1.000 | 0.222 | 0.444 | 0.667 | 0.778 | 1.000 | 0.518 | 0.966 |
| probability, τ 1, learned threshold | 2 | 1 / 2 / 1 / 12 | 1.000 | 1.000 | 0.793 | 0.961 | 0.793 | 0.966 | -0.063 | +0.000 | 1.000 | 1.000 | 0.222 | 0.444 | 0.667 | 0.778 | 1.000 | 0.518 | 0.966 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 12 / 2 / 1 / 12 | 1.000 | 1.000 | 0.784 | 0.950 | 0.923 | 0.784 | -0.182 | -0.182 | 1.000 | 1.000 | 0.556 | 0.556 | 0.778 | 0.889 | 1.000 | 0.764 | 0.784 |
| log-probability, τ 0.5, in-batch quantile | 2 | 12 / 2 / 1 / 12 | 1.000 | 1.000 | 0.878 | 0.957 | 0.902 | 0.878 | -0.088 | -0.088 | 1.000 | 1.000 | 0.444 | 0.444 | 0.889 | 0.889 | 0.889 | 0.840 | 0.878 |
| probability, τ 1, in-batch quantile | 0.5 | 1 / 2 / 1 / 12 | 1.000 | 1.000 | 0.933 | 0.971 | 0.933 | 0.749 | +0.076 | -0.217 | 1.000 | 1.000 | 0.444 | 0.667 | 0.778 | 0.889 | 1.000 | 0.517 | 0.749 |
| probability, τ 1, in-batch quantile | 2 | 1 / 2 / 1 / 12 | 1.000 | 1.000 | 0.927 | 0.963 | 0.927 | 0.954 | +0.071 | -0.012 | 1.000 | 1.000 | 0.333 | 0.222 | 0.778 | 0.889 | 0.889 | 0.518 | 0.954 |

## α = 0.2 (target coverage 0.8), per-step MLP, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 4 / 12 | 0.622 | 0.547 | | | | 1.000 [1.000, 1.000] | | 0.695 | | | 0.889 [0.667, 1.000] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 1 | 0.649 | 0.538 | | | -0.009 | 1.000 [1.000, 1.000] | | 0.437 | | -0.258 | 0.778 [0.000, 1.000] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 1 | 0.649 | 0.538 | | | -0.009 | 1.000 [1.000, 1.000] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 1 | 0.649 | 0.538 | | | -0.009 | 1.000 [1.000, 1.000] | | | | | |
| log-probability, τ 0.5, learned threshold | 0.5 | 1 | 0.638 | 0.539 | +0.001 [-0.024, +0.015] | +0.001 [-0.024, +0.015] | -0.008 | 1.000 [1.000, 1.000] | 0.5 | 0.414 | -0.023 [-0.071, -0.012] | -0.281 | 0.778 [0.000, 1.000] |
| probability, τ 1, learned threshold | 0.5 | 1 | 0.638 | 0.547 | +0.009 [+0.000, +0.015] | +0.009 [+0.000, +0.015] | +0.000 | 1.000 [1.000, 1.000] | 0.5 | 0.430 | -0.007 [-0.071, +0.017] | -0.265 | 0.778 [0.000, 1.000] |
| log-probability, τ 0.5, in-batch quantile | 2 | 1 | 0.589 | 0.555 | +0.017 [+0.000, +0.025] | +0.017 [+0.000, +0.025] | +0.009 | 1.000 [1.000, 1.000] | 0.5 | 0.800 | +0.363 [+0.143, +0.399] | +0.105 | 1.000 [1.000, 1.000] |
| probability, τ 1, in-batch quantile | 0.5 | 1 | 0.598 | 0.567 | +0.029 [+0.000, +0.033] | +0.029 [+0.000, +0.033] | +0.020 | 1.000 [1.000, 1.000] | 0.5 | 0.835 | +0.399 [+0.214, +0.459] | +0.141 | 1.000 [1.000, 1.000] |

### α = 0.2 (target coverage 0.8), per-step MLP, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 1 / 1 / 1 / 12 | 0.620 | 0.649 | 0.538 | 0.538 | 0.538 | 0.437 | | | 1.000 | 0.778 | 0.556 | 0.333 | 0.667 | 0.889 | 1.000 | | 0.437 |
| control, selected by the validation soft size of probability, τ 1 | | 1 / 1 / 1 / 12 | 0.506 | 0.649 | 0.538 | 0.538 | 0.538 | 0.437 | | | 1.000 | 0.778 | 0.556 | 0.333 | 0.667 | 0.889 | 1.000 | | 0.437 |
| log-probability, τ 0.5, learned threshold | 0.5 | 1 / 1 / 1 / 12 | 0.614 | 0.638 | 0.539 | 0.539 | 0.539 | 0.414 | +0.001 | -0.023 | 1.000 | 0.778 | 0.556 | 0.556 | 0.667 | 0.889 | 1.000 | 0.437 | 0.414 |
| log-probability, τ 0.5, learned threshold | 2 | 1 / 1 / 1 / 12 | 0.611 | 0.639 | 0.539 | 0.539 | 0.539 | 0.560 | +0.001 | +0.123 | 1.000 | 0.889 | 0.556 | 0.444 | 0.667 | 1.000 | 1.000 | 0.547 | 0.560 |
| probability, τ 1, learned threshold | 0.5 | 1 / 1 / 1 / 12 | 0.506 | 0.638 | 0.547 | 0.547 | 0.547 | 0.430 | +0.009 | -0.007 | 1.000 | 0.778 | 0.556 | 0.556 | 0.667 | 0.889 | 1.000 | 0.515 | 0.430 |
| probability, τ 1, learned threshold | 2 | 1 / 1 / 1 / 12 | 0.506 | 0.638 | 0.547 | 0.547 | 0.547 | 0.430 | +0.009 | -0.007 | 1.000 | 0.778 | 0.556 | 0.556 | 0.667 | 0.889 | 1.000 | 0.515 | 0.430 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 1 / 1 / 1 / 12 | 0.590 | 0.611 | 0.555 | 0.555 | 0.555 | 0.800 | +0.017 | +0.363 | 1.000 | 1.000 | 0.444 | 0.444 | 0.778 | 0.889 | 1.000 | 0.787 | 0.800 |
| log-probability, τ 0.5, in-batch quantile | 2 | 1 / 1 / 1 / 12 | 0.579 | 0.589 | 0.555 | 0.555 | 0.555 | 0.796 | +0.017 | +0.359 | 1.000 | 1.000 | 0.444 | 0.333 | 0.778 | 0.778 | 1.000 | 0.777 | 0.796 |
| probability, τ 1, in-batch quantile | 0.5 | 1 / 1 / 1 / 12 | 0.505 | 0.598 | 0.567 | 0.567 | 0.567 | 0.835 | +0.029 | +0.399 | 1.000 | 1.000 | 0.444 | 0.333 | 0.778 | 0.889 | 1.000 | 0.517 | 0.835 |
| probability, τ 1, in-batch quantile | 2 | 1 / 1 / 1 / 12 | 0.505 | 0.598 | 0.559 | 0.559 | 0.559 | 0.717 | +0.021 | +0.280 | 1.000 | 1.000 | 0.444 | 0.556 | 0.778 | 0.889 | 1.000 | 0.517 | 0.717 |

## α = 0.2 (target coverage 0.8), 1-layer Transformer, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 2 / 12 | 0.729 | 0.664 | | | | 1.000 [1.000, 1.000] | | 0.811 | | | 1.000 [1.000, 1.000] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 1 | 0.708 | 0.791 | | | +0.127 | 1.000 [1.000, 1.000] | | 0.723 | | -0.088 | 1.000 [1.000, 1.000] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 2 | 0.705 | 0.894 | | | +0.229 | 1.000 [1.000, 1.000] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 1 | 0.708 | 0.791 | | | +0.127 | 1.000 [1.000, 1.000] | | | | | |
| log-probability, τ 0.5, learned threshold | 0.5 | 2 | 0.613 | 0.782 | -0.111 [-0.152, +0.000] | -0.009 [-0.090, +0.039] | +0.118 | 1.000 [1.000, 1.000] | 0.5 | 0.765 | +0.042 [-0.037, +0.162] | -0.046 | 1.000 [1.000, 1.000] |
| probability, τ 1, learned threshold | 0.5 | 2 | 0.628 | 0.782 | -0.009 [-0.090, +0.039] | -0.009 [-0.090, +0.039] | +0.118 | 1.000 [1.000, 1.000] | 0.5 | 0.750 | +0.027 [-0.063, +0.162] | -0.061 | 1.000 [1.000, 1.000] |
| log-probability, τ 0.5, in-batch quantile | 2 | 2 | 0.676 | 0.725 | -0.169 [-0.209, -0.071] | -0.066 [-0.145, -0.018] | +0.060 | 1.000 [1.000, 1.000] | 2 | 0.639 | -0.084 [-0.165, +0.071] | -0.172 | 1.000 [1.000, 1.000] |
| probability, τ 1, in-batch quantile | 2 | 2 | 0.708 | 0.732 | -0.059 [-0.145, -0.005] | -0.059 [-0.145, -0.005] | +0.068 | 1.000 [1.000, 1.000] | 2 | 0.780 | +0.057 [-0.005, +0.143] | -0.031 | 1.000 [1.000, 1.000] |

### α = 0.2 (target coverage 0.8), 1-layer Transformer, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 2 / 1 / 8 / 12 | 0.672 | 0.705 | 0.894 | 0.791 | 0.708 | 0.723 | | | 1.000 | 1.000 | 0.222 | 0.222 | 0.778 | 1.000 | 1.000 | | 0.723 |
| control, selected by the validation soft size of probability, τ 1 | | 1 / 1 / 8 / 12 | 0.512 | 0.708 | 0.791 | 0.791 | 0.708 | 0.723 | | | 1.000 | 1.000 | 0.222 | 0.222 | 0.444 | 0.667 | 1.000 | | 0.723 |
| log-probability, τ 0.5, learned threshold | 0.5 | 2 / 2 / 2 / 12 | 0.625 | 0.613 | 0.782 | 0.782 | 0.782 | 0.765 | -0.111 | +0.042 | 1.000 | 1.000 | 0.222 | 0.444 | 0.333 | 0.778 | 1.000 | 0.738 | 0.765 |
| log-probability, τ 0.5, learned threshold | 2 | 2 / 2 / 2 / 12 | 0.619 | 0.614 | 0.745 | 0.745 | 0.745 | 0.778 | -0.149 | +0.055 | 1.000 | 1.000 | 0.222 | 0.333 | 0.333 | 0.667 | 1.000 | 0.774 | 0.778 |
| probability, τ 1, learned threshold | 0.5 | 2 / 2 / 2 / 12 | 0.510 | 0.628 | 0.782 | 0.782 | 0.782 | 0.750 | -0.009 | +0.027 | 1.000 | 1.000 | 0.222 | 0.444 | 0.444 | 0.778 | 1.000 | 0.518 | 0.750 |
| probability, τ 1, learned threshold | 2 | 2 / 2 / 2 / 12 | 0.510 | 0.628 | 0.782 | 0.782 | 0.782 | 0.750 | -0.009 | +0.027 | 1.000 | 1.000 | 0.222 | 0.444 | 0.444 | 0.778 | 1.000 | 0.518 | 0.750 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 2 / 2 / 9 / 12 | 0.684 | 0.727 | 0.854 | 0.854 | 0.643 | 0.713 | -0.040 | -0.010 | 1.000 | 1.000 | 0.111 | 0.556 | 0.444 | 0.667 | 0.889 | 0.691 | 0.713 |
| log-probability, τ 0.5, in-batch quantile | 2 | 2 / 2 / 2 / 12 | 0.648 | 0.676 | 0.725 | 0.725 | 0.725 | 0.639 | -0.169 | -0.084 | 1.000 | 1.000 | 0.111 | 0.444 | 0.667 | 0.889 | 0.889 | 0.640 | 0.639 |
| probability, τ 1, in-batch quantile | 0.5 | 2 / 2 / 2 / 12 | 0.511 | 0.741 | 0.771 | 0.771 | 0.771 | 0.656 | -0.020 | -0.067 | 1.000 | 1.000 | 0.222 | 0.667 | 0.556 | 0.667 | 0.889 | 0.517 | 0.656 |
| probability, τ 1, in-batch quantile | 2 | 2 / 2 / 2 / 12 | 0.511 | 0.708 | 0.732 | 0.732 | 0.732 | 0.780 | -0.059 | +0.057 | 1.000 | 1.000 | 0.111 | 0.222 | 0.444 | 0.889 | 0.889 | 0.517 | 0.780 |

## Convergence

36 of 36 runs have a training loss that does not meet the 1% rule (relative change of the mean of the last 10% of epochs against the 10% before); the absolute change is given beside it, since a loss near zero can fail the relative rule on noise alone.

| Scorer | α | Arm | Weight | Epochs | Cls: first N | Cls: stays from N | Cls: rel. change, last 10% | Cls: abs. change, last 10% | Cls: converged (1% rule) | Size: first N | Size: stays from N | Size: rel. change, last 10% | Size: abs. change, last 10% | Size: converged (1% rule) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 0.1 | cross-entropy continued (control) |  | 12 | never | never | 67.22% | -0.0099 | **no** | not trained | | | |  |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 0.5 | 12 | never | never | 29.12% | -0.0174 | **no** | never | never | 1.46% | -0.0010 | **no** |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 2 | 12 | never | never | 32.87% | -0.0239 | **no** | never | never | 3.80% | -0.0027 | **no** |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 0.5 | 12 | never | never | 22.34% | -0.0137 | **no** | 11 | 11 | 0.82% | -0.0039 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 2 | 12 | never | never | 22.34% | -0.0137 | **no** | 11 | 11 | 0.82% | -0.0039 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | never | never | 9.81% | +0.0152 | **no** | never | never | 18.07% | -0.0122 | **no** |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 2 | 12 | never | never | 84.57% | +0.0851 | **no** | never | never | 35.53% | -0.0209 | **no** |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 0.5 | 12 | never | never | 57.06% | -0.1015 | **no** | never | never | 17.61% | -0.0723 | **no** |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 2 | 12 | never | never | 72.53% | -0.1056 | **no** | never | never | 18.90% | -0.0734 | **no** |
| per-step MLP | 0.2 | cross-entropy continued (control) |  | 12 | never | never | 67.22% | -0.0099 | **no** | not trained | | | |  |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 0.5 | 12 | never | never | 27.62% | -0.0166 | **no** | never | never | 2.91% | -0.0018 | **no** |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 2 | 12 | never | never | 40.20% | -0.0243 | **no** | never | never | 3.53% | -0.0022 | **no** |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 0.5 | 12 | never | never | 22.34% | -0.0137 | **no** | 11 | never | 1.70% | -0.0075 | **no** |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 2 | 12 | never | never | 22.31% | -0.0137 | **no** | 11 | never | 1.70% | -0.0075 | **no** |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | never | never | 9.81% | +0.0152 | **no** | never | never | 18.07% | -0.0122 | **no** |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 2 | 12 | never | never | 84.57% | +0.0851 | **no** | never | never | 35.53% | -0.0209 | **no** |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 0.5 | 12 | never | never | 57.06% | -0.1015 | **no** | never | never | 17.61% | -0.0723 | **no** |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 2 | 12 | never | never | 72.53% | -0.1056 | **no** | never | never | 18.90% | -0.0734 | **no** |
| 1-layer Transformer | 0.1 | cross-entropy continued (control) |  | 12 | never | never | 13.85% | -0.0010 | **no** | not trained | | | |  |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 0.5 | 12 | never | never | 6.31% | -0.0010 | **no** | never | never | 2.45% | -0.0015 | **no** |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 2 | 12 | never | never | 5.17% | -0.0008 | **no** | never | never | 2.44% | -0.0015 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 0.5 | 12 | never | never | 6.83% | -0.0011 | **no** | 11 | 11 | 0.89% | -0.0039 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 2 | 12 | never | never | 6.84% | -0.0011 | **no** | 11 | 11 | 0.89% | -0.0039 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | never | never | 57.86% | -0.0749 | **no** | never | never | 2.92% | +0.0012 | **no** |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 2 | 12 | never | never | 26.51% | -0.0133 | **no** | never | never | 1.37% | -0.0005 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 0.5 | 12 | never | never | 32.60% | -0.0287 | **no** | 12 | 12 | 0.50% | -0.0017 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 2 | 12 | never | never | 8.85% | +0.0020 | **no** | never | never | 2.12% | -0.0066 | **no** |
| 1-layer Transformer | 0.2 | cross-entropy continued (control) |  | 12 | never | never | 13.85% | -0.0010 | **no** | not trained | | | |  |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 0.5 | 12 | never | never | 6.46% | -0.0011 | **no** | never | never | 3.92% | -0.0022 | **no** |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 2 | 12 | never | never | 5.70% | -0.0009 | **no** | never | never | 3.95% | -0.0022 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 0.5 | 12 | never | never | 6.82% | -0.0011 | **no** | 11 | never | 1.84% | -0.0073 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 2 | 12 | never | never | 6.80% | -0.0011 | **no** | 11 | never | 1.84% | -0.0073 | **no** |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | never | never | 57.86% | -0.0749 | **no** | never | never | 2.92% | +0.0012 | **no** |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 2 | 12 | never | never | 26.51% | -0.0133 | **no** | never | never | 1.37% | -0.0005 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 0.5 | 12 | never | never | 32.60% | -0.0287 | **no** | 12 | 12 | 0.50% | -0.0017 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 2 | 12 | never | never | 8.85% | +0.0020 | **no** | never | never | 2.12% | -0.0066 | **no** |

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
