# cp_size_weight_grid_300ep on PRM800K, start from the best checkpoint

Every run starts from the epoch of lowest validation cross-entropy of the cross-entropy run of the same scorer (the same checkpoint for every α) (cp_ce_converged, `assets/experiments/c006_conformal_training_prm800k/cp_size_weight_grid_300ep/smoke/ce_start`) and trains for 12 more epochs with a fresh AdamW state (2 warm-up epochs), seed 0, batch 8, on all training traces (train_cls, train_size), with the optimiser settings of its scorer (per-step MLP: learning rate 0.0001, step schedule, weight decay 0.1, input dropout 0.3; 1-layer Transformer: learning rate 0.0001, step schedule, weight decay 0.1, input dropout 0.3). Fine-tunes: cross-entropy + weight × mean soft relative set size; the control continues with cross-entropy alone. Every run is trained and evaluated at its own α. Epochs count from 1 from the start of the fine-tune. Test: calibrated on the calibration split, evaluated on the test split. The baseline is the cross-entropy run the fine-tunes start from, evaluated from its saved logits at its epoch of lowest validation cross-entropy and at its last epoch.

**Selection.** The selected epoch of a fine-tune is the one with the lowest validation soft set size of its own set-size loss (same space and temperature as in training), at the threshold calibrated on validation at the run's α with the two-fold protocol of the validation set size: the validation split is cut into the same two fixed halves, the threshold is calibrated on one half (split conformal), the soft size is taken on the other, both ways, and the two are averaged. The training threshold is not used: on a model that fits its training traces it is far too small for held-out traces. The control's headline epoch is the one with the lowest validation cross-entropy; beside it, for each loss, the control at the epoch with the lowest validation soft size of that loss (same protocol), so every fine-tune has a like-for-like control (*vs like-for-like control*). Secondary checkpoints of every run: lowest validation cross-entropy, lowest calibrated validation relative set size at α, last epoch. In the headline, the weight per loss and threshold method is chosen by the calibrated real validation relative set size of the selected checkpoint (the soft losses are not comparable across losses), and for the last-epoch columns by that of the last epoch; every weight is in the full tables and the figures. Differences are test relative set size minus that of the comparison (negative = smaller sets). *Soft size of its loss at the test threshold* is the run's own set-size loss at the calibrated test threshold, beside the real test relative set size.

**Intervals.** Several traces share a problem, so intervals come from a bootstrap over problems, not traces: 200 resamples of the 3 test problems (9 traces), threshold calibrated once on the whole calibration split; seed fixed, the same resamples for every checkpoint (paired). Coverage intervals are 95% percentile intervals; the intervals of the differences against a control are paired (the same resampled problems for both checkpoints). The point values are those of the whole calibration and test splits. Differences against the baseline have no interval.

## α = 0.1 (target coverage 0.9), per-step MLP, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 4 / 12 | 1.000 | 0.636 | | | | 1.000 [1.000, 1.000] | | 0.922 | | | 1.000 [1.000, 1.000] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 3 | 1.000 | 0.636 | | | +0.000 | 1.000 [1.000, 1.000] | | 0.668 | | -0.255 | 1.000 [1.000, 1.000] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 12 | 1.000 | 0.668 | | | +0.031 | 1.000 [1.000, 1.000] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 1 | 1.000 | 0.636 | | | +0.000 | 1.000 [1.000, 1.000] | | | | | |
| log-probability, τ 0.5, learned threshold | 0.5 | 12 | 1.000 | 0.635 | -0.033 [-0.071, -0.024] | -0.001 [-0.026, +0.040] | -0.001 | 1.000 [1.000, 1.000] | 0.5 | 0.635 | -0.033 [-0.071, -0.024] | -0.287 | 1.000 [1.000, 1.000] |
| probability, τ 1, learned threshold | 0.5 | 1 | 1.000 | 0.636 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 | 1.000 [1.000, 1.000] | 0.5 | 0.630 | -0.038 [-0.071, -0.024] | -0.293 | 1.000 [1.000, 1.000] |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | 1.000 | 0.617 | -0.051 [-0.071, -0.045] | -0.019 [-0.041, +0.010] | -0.019 | 1.000 [1.000, 1.000] | 0.5 | 0.617 | -0.051 [-0.071, -0.045] | -0.305 | 1.000 [1.000, 1.000] |
| probability, τ 1, in-batch quantile | 0.5 | 1 | 1.000 | 0.655 | +0.019 [+0.000, +0.033] | +0.019 [+0.000, +0.033] | +0.019 | 1.000 [1.000, 1.000] | 0.5 | 0.617 | -0.051 [-0.071, -0.045] | -0.305 | 1.000 [1.000, 1.000] |

### α = 0.1 (target coverage 0.9), per-step MLP, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 12 / 3 / 1 / 12 | 1.000 | 1.000 | 0.668 | 0.636 | 0.636 | 0.668 | | | 1.000 | 1.000 | 0.556 | 0.556 | 0.778 | 0.778 | 1.000 | | 0.668 |
| control, selected by the validation soft size of probability, τ 1 | | 1 / 3 / 1 / 12 | 1.000 | 1.000 | 0.636 | 0.636 | 0.636 | 0.668 | | | 1.000 | 1.000 | 0.444 | 0.556 | 0.778 | 0.889 | 1.000 | | 0.668 |
| log-probability, τ 0.5, learned threshold | 0.5 | 12 / 3 / 1 / 12 | 1.000 | 1.000 | 0.635 | 0.655 | 0.636 | 0.635 | -0.033 | -0.033 | 1.000 | 1.000 | 0.556 | 0.556 | 0.778 | 0.778 | 1.000 | 0.599 | 0.635 |
| log-probability, τ 0.5, learned threshold | 2 | 12 / 3 / 1 / 12 | 1.000 | 1.000 | 0.679 | 0.672 | 0.636 | 0.679 | +0.011 | +0.011 | 1.000 | 1.000 | 0.556 | 0.556 | 0.778 | 0.778 | 1.000 | 0.627 | 0.679 |
| probability, τ 1, learned threshold | 0.5 | 1 / 3 / 1 / 12 | 1.000 | 1.000 | 0.636 | 0.655 | 0.636 | 0.630 | +0.000 | -0.038 | 1.000 | 1.000 | 0.444 | 0.556 | 0.778 | 0.889 | 1.000 | 0.507 | 0.630 |
| probability, τ 1, learned threshold | 2 | 1 / 3 / 1 / 12 | 1.000 | 1.000 | 0.636 | 0.655 | 0.636 | 0.630 | +0.000 | -0.038 | 1.000 | 1.000 | 0.444 | 0.556 | 0.778 | 0.889 | 1.000 | 0.507 | 0.630 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 12 / 3 / 1 / 12 | 1.000 | 1.000 | 0.617 | 0.655 | 0.648 | 0.617 | -0.051 | -0.051 | 1.000 | 1.000 | 0.556 | 0.556 | 0.778 | 0.778 | 1.000 | 0.576 | 0.617 |
| log-probability, τ 0.5, in-batch quantile | 2 | 12 / 3 / 1 / 12 | 1.000 | 1.000 | 0.592 | 0.638 | 0.636 | 0.592 | -0.075 | -0.075 | 1.000 | 1.000 | 0.556 | 0.556 | 0.778 | 0.778 | 1.000 | 0.569 | 0.592 |
| probability, τ 1, in-batch quantile | 0.5 | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.655 | 0.655 | 0.655 | 0.617 | +0.019 | -0.051 | 1.000 | 1.000 | 0.444 | 0.556 | 0.778 | 0.889 | 1.000 | 0.506 | 0.617 |
| probability, τ 1, in-batch quantile | 2 | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.648 | 0.648 | 0.648 | 0.617 | +0.011 | -0.051 | 1.000 | 1.000 | 0.444 | 0.556 | 0.778 | 0.889 | 1.000 | 0.506 | 0.617 |

## α = 0.1 (target coverage 0.9), 1-layer Transformer, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 2 / 12 | 1.000 | 0.722 | | | | 1.000 [1.000, 1.000] | | 0.941 | | | 1.000 [1.000, 1.000] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 7 | 1.000 | 0.933 | | | +0.211 | 1.000 [1.000, 1.000] | | 0.937 | | -0.004 | 1.000 [1.000, 1.000] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 1 | 1.000 | 0.763 | | | +0.041 | 1.000 [1.000, 1.000] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 1 | 1.000 | 0.763 | | | +0.041 | 1.000 [1.000, 1.000] | | | | | |
| log-probability, τ 0.5, learned threshold | 0.5 | 1 | 1.000 | 0.753 | -0.010 [-0.030, +0.000] | -0.180 [-0.256, -0.142] | +0.030 | 1.000 [1.000, 1.000] | 0.5 | 0.932 | -0.006 [-0.010, +0.000] | -0.010 | 1.000 [1.000, 1.000] |
| probability, τ 1, learned threshold | 0.5 | 1 | 1.000 | 0.753 | -0.010 [-0.030, +0.000] | -0.180 [-0.256, -0.142] | +0.030 | 1.000 [1.000, 1.000] | 0.5 | 0.932 | -0.006 [-0.010, +0.000] | -0.010 | 1.000 [1.000, 1.000] |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 1 | 1.000 | 0.770 | +0.007 [-0.030, +0.030] | -0.164 [-0.256, -0.112] | +0.047 | 1.000 [1.000, 1.000] | 0.5 | 0.939 | +0.001 [+0.000, +0.002] | -0.003 | 1.000 [1.000, 1.000] |
| probability, τ 1, in-batch quantile | 0.5 | 1 | 1.000 | 0.770 | +0.007 [-0.030, +0.030] | -0.164 [-0.256, -0.112] | +0.047 | 1.000 [1.000, 1.000] | 0.5 | 0.928 | -0.010 [-0.018, +0.000] | -0.014 | 1.000 [1.000, 1.000] |

### α = 0.1 (target coverage 0.9), 1-layer Transformer, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 1 / 7 / 1 / 12 | 1.000 | 1.000 | 0.763 | 0.933 | 0.763 | 0.937 | | | 1.000 | 1.000 | 0.222 | 0.333 | 0.889 | 0.889 | 1.000 | | 0.937 |
| control, selected by the validation soft size of probability, τ 1 | | 1 / 7 / 1 / 12 | 1.000 | 1.000 | 0.763 | 0.933 | 0.763 | 0.937 | | | 1.000 | 1.000 | 0.222 | 0.333 | 0.889 | 0.889 | 1.000 | | 0.937 |
| log-probability, τ 0.5, learned threshold | 0.5 | 1 / 4 / 1 / 12 | 1.000 | 1.000 | 0.753 | 0.831 | 0.753 | 0.932 | -0.010 | -0.006 | 1.000 | 1.000 | 0.333 | 0.444 | 0.889 | 0.889 | 1.000 | 0.892 | 0.932 |
| log-probability, τ 0.5, learned threshold | 2 | 1 / 4 / 1 / 12 | 1.000 | 1.000 | 0.753 | 0.831 | 0.753 | 0.932 | -0.010 | -0.006 | 1.000 | 1.000 | 0.333 | 0.444 | 0.889 | 0.889 | 1.000 | 0.891 | 0.932 |
| probability, τ 1, learned threshold | 0.5 | 1 / 4 / 1 / 12 | 1.000 | 1.000 | 0.753 | 0.831 | 0.753 | 0.932 | -0.010 | -0.006 | 1.000 | 1.000 | 0.333 | 0.444 | 0.889 | 0.889 | 1.000 | 0.516 | 0.932 |
| probability, τ 1, learned threshold | 2 | 1 / 4 / 1 / 12 | 1.000 | 1.000 | 0.753 | 0.831 | 0.753 | 0.932 | -0.010 | -0.006 | 1.000 | 1.000 | 0.333 | 0.444 | 0.889 | 0.889 | 1.000 | 0.516 | 0.932 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 1 / 11 / 1 / 12 | 1.000 | 1.000 | 0.770 | 0.922 | 0.770 | 0.939 | +0.007 | +0.001 | 1.000 | 1.000 | 0.333 | 0.222 | 0.889 | 0.889 | 1.000 | 0.882 | 0.939 |
| log-probability, τ 0.5, in-batch quantile | 2 | 1 / 6 / 1 / 12 | 1.000 | 1.000 | 0.764 | 0.848 | 0.764 | 0.939 | +0.001 | +0.001 | 1.000 | 1.000 | 0.333 | 0.333 | 0.889 | 0.889 | 1.000 | 0.891 | 0.939 |
| probability, τ 1, in-batch quantile | 0.5 | 1 / 12 / 1 / 12 | 1.000 | 1.000 | 0.770 | 0.928 | 0.770 | 0.928 | +0.007 | -0.010 | 1.000 | 1.000 | 0.333 | 0.222 | 0.889 | 0.889 | 1.000 | 0.515 | 0.928 |
| probability, τ 1, in-batch quantile | 2 | 1 / 12 / 1 / 12 | 1.000 | 1.000 | 0.780 | 0.928 | 0.780 | 0.928 | +0.017 | -0.010 | 1.000 | 1.000 | 0.333 | 0.222 | 0.889 | 0.889 | 1.000 | 0.515 | 0.928 |

## α = 0.2 (target coverage 0.8), per-step MLP, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 4 / 12 | 0.622 | 0.547 | | | | 1.000 [1.000, 1.000] | | 0.695 | | | 0.889 [0.667, 1.000] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 3 | 0.607 | 0.547 | | | +0.000 | 1.000 [1.000, 1.000] | | 0.510 | | -0.185 | 0.889 [0.667, 1.000] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 1 | 0.622 | 0.547 | | | +0.000 | 1.000 [1.000, 1.000] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 1 | 0.622 | 0.547 | | | +0.000 | 1.000 [1.000, 1.000] | | | | | |
| log-probability, τ 0.5, learned threshold | 2 | 3 | 0.619 | 0.539 | -0.008 [-0.024, +0.000] | -0.008 [-0.024, +0.000] | -0.008 | 1.000 [1.000, 1.000] | 0.5 | 0.445 | -0.065 [-0.121, -0.030] | -0.250 | 0.889 [0.667, 1.000] |
| probability, τ 1, learned threshold | 0.5 | 1 | 0.622 | 0.547 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 | 1.000 [1.000, 1.000] | 0.5 | 0.451 | -0.059 [-0.121, -0.020] | -0.244 | 0.889 [0.667, 1.000] |
| log-probability, τ 0.5, in-batch quantile | 2 | 3 | 0.587 | 0.547 | +0.001 [-0.024, +0.015] | +0.001 [-0.024, +0.015] | +0.001 | 1.000 [1.000, 1.000] | 2 | 0.407 | -0.103 [-0.184, +0.000] | -0.288 | 0.889 [0.667, 1.000] |
| probability, τ 1, in-batch quantile | 0.5 | 1 | 0.622 | 0.547 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 | 1.000 [1.000, 1.000] | 0.5 | 0.462 | -0.048 [-0.094, +0.000] | -0.233 | 0.889 [0.667, 1.000] |

### α = 0.2 (target coverage 0.8), per-step MLP, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 1 / 3 / 3 / 12 | 0.602 | 0.622 | 0.547 | 0.547 | 0.547 | 0.510 | | | 1.000 | 0.889 | 0.444 | 0.556 | 0.778 | 0.889 | 1.000 | | 0.510 |
| control, selected by the validation soft size of probability, τ 1 | | 1 / 3 / 3 / 12 | 0.505 | 0.622 | 0.547 | 0.547 | 0.547 | 0.510 | | | 1.000 | 0.889 | 0.444 | 0.556 | 0.778 | 0.889 | 1.000 | | 0.510 |
| log-probability, τ 0.5, learned threshold | 0.5 | 2 / 3 / 2 / 12 | 0.602 | 0.620 | 0.547 | 0.539 | 0.547 | 0.445 | +0.001 | -0.065 | 1.000 | 0.889 | 0.444 | 0.556 | 0.778 | 0.889 | 1.000 | 0.452 | 0.445 |
| log-probability, τ 0.5, learned threshold | 2 | 3 / 3 / 3 / 12 | 0.601 | 0.619 | 0.539 | 0.539 | 0.539 | 0.435 | -0.008 | -0.075 | 1.000 | 0.889 | 0.444 | 0.556 | 0.778 | 0.889 | 1.000 | 0.450 | 0.435 |
| probability, τ 1, learned threshold | 0.5 | 1 / 3 / 1 / 12 | 0.505 | 0.622 | 0.547 | 0.547 | 0.547 | 0.451 | +0.000 | -0.059 | 1.000 | 0.889 | 0.444 | 0.556 | 0.778 | 0.889 | 1.000 | 0.502 | 0.451 |
| probability, τ 1, learned threshold | 2 | 1 / 3 / 1 / 12 | 0.505 | 0.622 | 0.547 | 0.547 | 0.547 | 0.451 | +0.000 | -0.059 | 1.000 | 0.889 | 0.444 | 0.556 | 0.778 | 0.889 | 1.000 | 0.502 | 0.451 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 3 / 3 / 2 / 12 | 0.596 | 0.613 | 0.547 | 0.547 | 0.556 | 0.435 | +0.001 | -0.075 | 1.000 | 0.889 | 0.444 | 0.556 | 0.778 | 0.889 | 1.000 | 0.449 | 0.435 |
| log-probability, τ 0.5, in-batch quantile | 2 | 3 / 3 / 5 / 12 | 0.583 | 0.587 | 0.547 | 0.547 | 0.555 | 0.407 | +0.001 | -0.103 | 1.000 | 0.889 | 0.444 | 0.556 | 0.778 | 0.889 | 1.000 | 0.449 | 0.407 |
| probability, τ 1, in-batch quantile | 0.5 | 1 / 1 / 2 / 12 | 0.505 | 0.622 | 0.547 | 0.547 | 0.556 | 0.462 | +0.000 | -0.048 | 1.000 | 0.889 | 0.444 | 0.556 | 0.778 | 0.889 | 1.000 | 0.502 | 0.462 |
| probability, τ 1, in-batch quantile | 2 | 1 / 1 / 2 / 12 | 0.505 | 0.622 | 0.547 | 0.547 | 0.556 | 0.450 | +0.000 | -0.060 | 1.000 | 0.889 | 0.444 | 0.556 | 0.778 | 0.889 | 1.000 | 0.502 | 0.450 |

## α = 0.2 (target coverage 0.8), 1-layer Transformer, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 2 / 12 | 0.729 | 0.664 | | | | 1.000 [1.000, 1.000] | | 0.811 | | | 1.000 [1.000, 1.000] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 7 | 0.704 | 0.885 | | | +0.221 | 1.000 [1.000, 1.000] | | 0.922 | | +0.111 | 1.000 [1.000, 1.000] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 10 | 0.680 | 0.932 | | | +0.267 | 1.000 [1.000, 1.000] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 9 | 0.680 | 0.922 | | | +0.257 | 1.000 [1.000, 1.000] | | | | | |
| log-probability, τ 0.5, learned threshold | 2 | 12 | 0.689 | 0.852 | -0.079 [-0.143, -0.054] | -0.033 [-0.071, +0.006] | +0.188 | 1.000 [1.000, 1.000] | 2 | 0.852 | -0.069 [-0.143, -0.024] | +0.042 | 1.000 [1.000, 1.000] |
| probability, τ 1, learned threshold | 0.5 | 8 | 0.692 | 0.768 | -0.154 [-0.182, -0.111] | -0.118 [-0.149, -0.071] | +0.103 | 1.000 [1.000, 1.000] | 0.5 | 0.847 | -0.075 [-0.143, -0.024] | +0.036 | 1.000 [1.000, 1.000] |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | 0.722 | 0.809 | -0.123 [-0.143, -0.111] | -0.076 [-0.092, -0.051] | +0.145 | 1.000 [1.000, 1.000] | 0.5 | 0.809 | -0.113 [-0.143, -0.081] | -0.002 | 1.000 [1.000, 1.000] |
| probability, τ 1, in-batch quantile | 2 | 12 | 0.703 | 0.818 | -0.104 [-0.143, -0.054] | -0.067 [-0.092, -0.024] | +0.154 | 1.000 [1.000, 1.000] | 2 | 0.818 | -0.104 [-0.143, -0.054] | +0.007 | 1.000 [1.000, 1.000] |

### α = 0.2 (target coverage 0.8), 1-layer Transformer, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 10 / 7 / 11 / 12 | 0.666 | 0.680 | 0.932 | 0.885 | 0.922 | 0.922 | | | 1.000 | 1.000 | 0.222 | 0.333 | 0.667 | 1.000 | 1.000 | | 0.922 |
| control, selected by the validation soft size of probability, τ 1 | | 9 / 7 / 11 / 12 | 0.512 | 0.680 | 0.922 | 0.885 | 0.922 | 0.922 | | | 1.000 | 1.000 | 0.222 | 0.333 | 0.667 | 0.889 | 1.000 | | 0.922 |
| log-probability, τ 0.5, learned threshold | 0.5 | 12 / 4 / 11 / 12 | 0.677 | 0.693 | 0.847 | 0.661 | 0.837 | 0.847 | -0.085 | -0.075 | 1.000 | 1.000 | 0.444 | 0.444 | 0.778 | 0.889 | 1.000 | 0.776 | 0.847 |
| log-probability, τ 0.5, learned threshold | 2 | 12 / 4 / 12 / 12 | 0.678 | 0.689 | 0.852 | 0.661 | 0.852 | 0.852 | -0.079 | -0.069 | 1.000 | 1.000 | 0.444 | 0.444 | 0.778 | 0.889 | 1.000 | 0.785 | 0.852 |
| probability, τ 1, learned threshold | 0.5 | 8 / 4 / 11 / 12 | 0.512 | 0.692 | 0.768 | 0.661 | 0.837 | 0.847 | -0.154 | -0.075 | 1.000 | 1.000 | 0.333 | 0.444 | 0.667 | 0.778 | 1.000 | 0.514 | 0.847 |
| probability, τ 1, learned threshold | 2 | 8 / 4 / 11 / 12 | 0.512 | 0.692 | 0.768 | 0.661 | 0.837 | 0.847 | -0.154 | -0.075 | 1.000 | 1.000 | 0.333 | 0.444 | 0.667 | 0.778 | 1.000 | 0.514 | 0.847 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 12 / 11 / 5 / 12 | 0.694 | 0.722 | 0.809 | 0.790 | 0.656 | 0.809 | -0.123 | -0.113 | 1.000 | 1.000 | 0.222 | 0.222 | 0.667 | 0.889 | 1.000 | 0.734 | 0.809 |
| log-probability, τ 0.5, in-batch quantile | 2 | 12 / 6 / 4 / 12 | 0.696 | 0.731 | 0.798 | 0.667 | 0.667 | 0.798 | -0.134 | -0.124 | 1.000 | 1.000 | 0.333 | 0.333 | 0.778 | 0.889 | 1.000 | 0.728 | 0.798 |
| probability, τ 1, in-batch quantile | 0.5 | 12 / 12 / 12 / 12 | 0.512 | 0.708 | 0.809 | 0.809 | 0.809 | 0.809 | -0.113 | -0.113 | 1.000 | 1.000 | 0.222 | 0.222 | 0.667 | 0.889 | 1.000 | 0.513 | 0.809 |
| probability, τ 1, in-batch quantile | 2 | 12 / 12 / 11 / 12 | 0.512 | 0.703 | 0.818 | 0.818 | 0.803 | 0.818 | -0.104 | -0.104 | 1.000 | 1.000 | 0.222 | 0.222 | 0.667 | 0.889 | 1.000 | 0.513 | 0.818 |

## Convergence

36 of 36 runs have a training loss that does not meet the 1% rule (relative change of the mean of the last 10% of epochs against the 10% before); the absolute change is given beside it, since a loss near zero can fail the relative rule on noise alone.

| Scorer | α | Arm | Weight | Epochs | Cls: first N | Cls: stays from N | Cls: rel. change, last 10% | Cls: abs. change, last 10% | Cls: converged (1% rule) | Size: first N | Size: stays from N | Size: rel. change, last 10% | Size: abs. change, last 10% | Size: converged (1% rule) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 0.1 | cross-entropy continued (control) |  | 12 | never | never | 5.22% | -0.0665 | **no** | not trained | | | |  |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 0.5 | 12 | never | never | 4.67% | -0.0688 | **no** | never | never | 2.07% | -0.0048 | **no** |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 2 | 12 | never | never | 3.90% | -0.0580 | **no** | never | never | 6.34% | -0.0148 | **no** |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 0.5 | 12 | never | never | 4.90% | -0.0723 | **no** | 10 | 10 | 0.25% | +0.0012 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 2 | 12 | never | never | 4.90% | -0.0723 | **no** | 10 | 10 | 0.25% | +0.0012 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | never | never | 4.96% | +0.0717 | **no** | never | never | 4.16% | -0.0090 | **no** |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 2 | 12 | never | never | 6.88% | +0.0988 | **no** | never | never | 4.25% | +0.0092 | **no** |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 0.5 | 12 | never | never | 4.60% | +0.0679 | **no** | 12 | 12 | 0.65% | -0.0032 | yes |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 2 | 12 | never | never | 4.71% | +0.0690 | **no** | 12 | 12 | 0.65% | -0.0032 | yes |
| per-step MLP | 0.2 | cross-entropy continued (control) |  | 12 | never | never | 5.22% | -0.0665 | **no** | not trained | | | |  |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 0.5 | 12 | never | never | 4.72% | -0.0695 | **no** | never | never | 3.52% | +0.0059 | **no** |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 2 | 12 | never | never | 4.12% | -0.0607 | **no** | 10 | never | 3.18% | +0.0052 | **no** |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 0.5 | 12 | never | never | 4.90% | -0.0723 | **no** | 10 | 10 | 0.12% | +0.0006 | yes |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 2 | 12 | never | never | 4.90% | -0.0723 | **no** | 10 | 10 | 0.12% | +0.0006 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | never | never | 4.96% | +0.0717 | **no** | never | never | 4.16% | -0.0090 | **no** |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 2 | 12 | never | never | 6.88% | +0.0988 | **no** | never | never | 4.25% | +0.0092 | **no** |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 0.5 | 12 | never | never | 4.60% | +0.0679 | **no** | 12 | 12 | 0.65% | -0.0032 | yes |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 2 | 12 | never | never | 4.71% | +0.0690 | **no** | 12 | 12 | 0.65% | -0.0032 | yes |
| 1-layer Transformer | 0.1 | cross-entropy continued (control) |  | 12 | never | never | 22.92% | -0.0703 | **no** | not trained | | | |  |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 0.5 | 12 | never | never | 3.44% | -0.0119 | **no** | never | never | 3.88% | -0.0026 | **no** |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 2 | 12 | never | never | 3.66% | -0.0128 | **no** | never | never | 3.79% | -0.0025 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 0.5 | 12 | never | never | 3.41% | -0.0118 | **no** | 11 | 11 | 0.89% | -0.0039 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 2 | 12 | never | never | 3.41% | -0.0118 | **no** | 11 | 11 | 0.89% | -0.0039 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | never | never | 17.80% | -0.0755 | **no** | never | never | 17.93% | -0.0103 | **no** |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 2 | 12 | never | never | 8.97% | -0.0337 | **no** | never | never | 14.22% | -0.0076 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 0.5 | 12 | never | never | 17.14% | -0.0742 | **no** | never | never | 4.60% | -0.0185 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 2 | 12 | never | never | 5.45% | -0.0207 | **no** | never | never | 3.41% | -0.0132 | **no** |
| 1-layer Transformer | 0.2 | cross-entropy continued (control) |  | 12 | never | never | 22.92% | -0.0703 | **no** | not trained | | | |  |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 0.5 | 12 | never | never | 3.30% | -0.0114 | **no** | never | never | 4.92% | -0.0027 | **no** |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 2 | 12 | never | never | 3.04% | -0.0106 | **no** | never | never | 4.97% | -0.0027 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 0.5 | 12 | never | never | 3.41% | -0.0118 | **no** | 11 | never | 1.82% | -0.0074 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 2 | 12 | never | never | 3.40% | -0.0118 | **no** | 11 | never | 1.82% | -0.0074 | **no** |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | never | never | 17.80% | -0.0755 | **no** | never | never | 17.93% | -0.0103 | **no** |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 2 | 12 | never | never | 8.97% | -0.0337 | **no** | never | never | 14.22% | -0.0076 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 0.5 | 12 | never | never | 17.14% | -0.0742 | **no** | never | never | 4.60% | -0.0185 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 2 | 12 | never | never | 5.45% | -0.0207 | **no** | never | never | 3.41% | -0.0132 | **no** |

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
