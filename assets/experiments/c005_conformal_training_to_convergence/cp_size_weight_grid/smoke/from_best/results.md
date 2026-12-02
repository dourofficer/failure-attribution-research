# cp_size_weight_grid, start from the best checkpoint

Every run starts from the epoch of lowest validation cross-entropy of the cross-entropy run of the same scorer (the same checkpoint for every α) (cp_ce_converged) and trains for 12 more epochs, seed 0, all 10,000 training traces, with the regularisation of its scorer (per-step MLP: input dropout 0.5, weight decay 0.1; 1-layer Transformer: weight decay 0.5, input dropout 0.3). Fine-tunes: cross-entropy + weight × mean soft relative set size; the control continues with cross-entropy alone. Every run is trained and evaluated at its own α. Epochs count from 1 from the start of the fine-tune. Test: calibrated on the calibration split, evaluated on the test split. The baseline is read from `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/results.json`.

**Selection.** The selected epoch of a fine-tune is the one with the lowest validation soft set size of its own set-size loss (same space and temperature as in training), at the threshold calibrated on validation at the run's α with the two-fold protocol of the validation set size: the validation split is cut into the same two fixed halves, the threshold is calibrated on one half (split conformal), the soft size is taken on the other, both ways, and the two are averaged. The training threshold is not used: on a model that fits its training traces it is far too small for held-out traces. The control's headline epoch is the one with the lowest validation cross-entropy; beside it, for each loss, the control at the epoch with the lowest validation soft size of that loss (same protocol), so every fine-tune has a like-for-like control (*vs like-for-like control*). Secondary checkpoints of every run: lowest validation cross-entropy, lowest calibrated validation relative set size at α, last epoch. In the headline, the weight per loss and threshold method is chosen by the calibrated real validation relative set size of the selected checkpoint (the soft losses are not comparable across losses), and for the last-epoch columns by that of the last epoch; every weight is in the full tables and the figures. Differences are test relative set size minus that of the comparison (negative = smaller sets). *Soft size of its loss at the test threshold* is the run's own set-size loss at the calibrated test threshold, beside the real test relative set size.

## α = 0.1 (target coverage 0.9), per-step MLP, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control | vs control (headline) | vs baseline, best | Weight, last | Test rel. size, last | vs control, last | vs baseline, last | Test coverage, selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 6 | 1.000 | 0.892 | | | | | 0.903 | | | 1.000 |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 1 | 1.000 | 0.896 | | | +0.004 | | 0.850 | | -0.053 | 1.000 |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 9 | 1.000 | 0.698 | | | -0.194 | | | | | 1.000 |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 1 | 1.000 | 0.896 | | | +0.004 | | | | | 1.000 |
| log-probability, τ 0.5, learned threshold | 0.5 | 12 | 1.000 | 0.876 | +0.179 | -0.020 | -0.016 | 0.5 | 0.876 | +0.026 | -0.027 | 0.938 |
| probability, τ 1, learned threshold | 0.5 | 1 | 1.000 | 0.896 | +0.000 | +0.000 | +0.004 | 0.5 | 0.850 | +0.000 | -0.053 | 1.000 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | 1.000 | 0.723 | +0.025 | -0.173 | -0.169 | 0.5 | 0.723 | -0.127 | -0.180 | 1.000 |
| probability, τ 1, in-batch quantile | 0.5 | 1 | 1.000 | 0.903 | +0.007 | +0.007 | +0.011 | 0.5 | 0.718 | -0.132 | -0.185 | 1.000 |

### α = 0.1 (target coverage 0.9), per-step MLP, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 9 / 1 / 1 / 12 | 1.000 | 1.000 | 0.698 | 0.896 | 0.896 | 0.850 | | | 1.000 | 0.938 | 0.250 | 0.250 | 0.438 | 0.625 | 0.875 | | 0.850 |
| control, selected by the validation soft size of probability, τ 1 | | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.896 | 0.896 | 0.896 | 0.850 | | | 1.000 | 0.938 | 0.188 | 0.250 | 0.688 | 0.688 | 0.875 | | 0.850 |
| log-probability, τ 0.5, learned threshold | 0.5 | 12 / 1 / 1 / 12 | 1.000 | 1.000 | 0.876 | 0.900 | 0.900 | 0.876 | +0.179 | +0.026 | 0.938 | 0.938 | 0.250 | 0.250 | 0.500 | 0.625 | 0.750 | 0.858 | 0.876 |
| log-probability, τ 0.5, learned threshold | 2 | 9 / 1 / 1 / 12 | 1.000 | 1.000 | 0.702 | 0.900 | 0.900 | 0.866 | +0.004 | +0.016 | 1.000 | 1.000 | 0.250 | 0.250 | 0.500 | 0.750 | 0.875 | 0.840 | 0.866 |
| probability, τ 1, learned threshold | 0.5 | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.896 | 0.896 | 0.896 | 0.850 | +0.000 | +0.000 | 1.000 | 0.938 | 0.188 | 0.250 | 0.688 | 0.688 | 0.875 | 0.514 | 0.850 |
| probability, τ 1, learned threshold | 2 | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.896 | 0.896 | 0.896 | 0.850 | +0.000 | +0.000 | 1.000 | 0.938 | 0.188 | 0.250 | 0.688 | 0.688 | 0.875 | 0.514 | 0.850 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 12 / 1 / 1 / 12 | 1.000 | 1.000 | 0.723 | 0.907 | 0.907 | 0.723 | +0.025 | -0.127 | 1.000 | 1.000 | 0.312 | 0.312 | 0.500 | 0.750 | 1.000 | 0.721 | 0.723 |
| log-probability, τ 0.5, in-batch quantile | 2 | 12 / 1 / 1 / 12 | 1.000 | 1.000 | 0.668 | 0.900 | 0.900 | 0.668 | -0.030 | -0.183 | 0.938 | 0.938 | 0.312 | 0.312 | 0.562 | 0.750 | 0.938 | 0.677 | 0.668 |
| probability, τ 1, in-batch quantile | 0.5 | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.903 | 0.903 | 0.903 | 0.718 | +0.007 | -0.132 | 1.000 | 1.000 | 0.250 | 0.312 | 0.688 | 0.688 | 0.875 | 0.514 | 0.718 |
| probability, τ 1, in-batch quantile | 2 | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.903 | 0.903 | 0.903 | 0.883 | +0.007 | +0.033 | 1.000 | 1.000 | 0.250 | 0.312 | 0.688 | 0.688 | 0.875 | 0.514 | 0.883 |

## α = 0.1 (target coverage 0.9), 1-layer Transformer, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control | vs control (headline) | vs baseline, best | Weight, last | Test rel. size, last | vs control, last | vs baseline, last | Test coverage, selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 2 | 1.000 | 0.879 | | | | | 0.797 | | | 1.000 |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 1 | 1.000 | 0.740 | | | -0.139 | | 0.937 | | +0.141 | 1.000 |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 12 | 1.000 | 0.937 | | | +0.058 | | | | | 1.000 |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 1 | 1.000 | 0.740 | | | -0.139 | | | | | 1.000 |
| log-probability, τ 0.5, learned threshold | 0.5 | 12 | 1.000 | 0.937 | +0.000 | +0.197 | +0.058 | 0.5 | 0.937 | +0.000 | +0.141 | 1.000 |
| probability, τ 1, learned threshold | 0.5 | 1 | 1.000 | 0.740 | +0.000 | +0.000 | -0.139 | 0.5 | 0.937 | +0.000 | +0.141 | 1.000 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | 1.000 | 0.800 | -0.137 | +0.060 | -0.079 | 0.5 | 0.800 | -0.137 | +0.003 | 1.000 |
| probability, τ 1, in-batch quantile | 0.5 | 1 | 1.000 | 0.807 | +0.067 | +0.067 | -0.072 | 0.5 | 0.753 | -0.185 | -0.044 | 1.000 |

### α = 0.1 (target coverage 0.9), 1-layer Transformer, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 12 / 1 / 1 / 12 | 1.000 | 1.000 | 0.937 | 0.740 | 0.740 | 0.937 | | | 1.000 | 1.000 | 0.375 | 0.375 | 0.562 | 0.875 | 0.938 | | 0.937 |
| control, selected by the validation soft size of probability, τ 1 | | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.740 | 0.740 | 0.740 | 0.937 | | | 1.000 | 1.000 | 0.250 | 0.375 | 0.688 | 0.750 | 0.875 | | 0.937 |
| log-probability, τ 0.5, learned threshold | 0.5 | 12 / 1 / 1 / 12 | 1.000 | 1.000 | 0.937 | 0.744 | 0.744 | 0.937 | +0.000 | +0.000 | 1.000 | 1.000 | 0.375 | 0.375 | 0.562 | 0.812 | 0.938 | 0.907 | 0.937 |
| log-probability, τ 0.5, learned threshold | 2 | 12 / 1 / 1 / 12 | 1.000 | 1.000 | 0.930 | 0.770 | 0.770 | 0.930 | -0.007 | -0.007 | 1.000 | 1.000 | 0.375 | 0.375 | 0.625 | 0.812 | 0.938 | 0.909 | 0.930 |
| probability, τ 1, learned threshold | 0.5 | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.740 | 0.740 | 0.740 | 0.937 | +0.000 | +0.000 | 1.000 | 1.000 | 0.250 | 0.375 | 0.688 | 0.750 | 0.875 | 0.514 | 0.937 |
| probability, τ 1, learned threshold | 2 | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.740 | 0.740 | 0.740 | 0.937 | +0.000 | +0.000 | 1.000 | 1.000 | 0.250 | 0.375 | 0.688 | 0.750 | 0.875 | 0.514 | 0.937 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 12 / 1 / 1 / 12 | 1.000 | 1.000 | 0.800 | 0.811 | 0.811 | 0.800 | -0.137 | -0.137 | 1.000 | 1.000 | 0.250 | 0.250 | 0.625 | 0.688 | 0.812 | 0.784 | 0.800 |
| log-probability, τ 0.5, in-batch quantile | 2 | 6 / 1 / 1 / 12 | 1.000 | 1.000 | 0.641 | 0.822 | 0.822 | 0.789 | -0.296 | -0.149 | 0.938 | 1.000 | 0.188 | 0.125 | 0.500 | 0.688 | 0.812 | 0.786 | 0.789 |
| probability, τ 1, in-batch quantile | 0.5 | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.807 | 0.807 | 0.807 | 0.753 | +0.067 | -0.185 | 1.000 | 1.000 | 0.250 | 0.188 | 0.625 | 0.688 | 0.875 | 0.514 | 0.753 |
| probability, τ 1, in-batch quantile | 2 | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.811 | 0.811 | 0.811 | 0.936 | +0.071 | -0.002 | 1.000 | 1.000 | 0.250 | 0.250 | 0.562 | 0.688 | 0.875 | 0.514 | 0.936 |

## α = 0.2 (target coverage 0.8), per-step MLP, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control | vs control (headline) | vs baseline, best | Weight, last | Test rel. size, last | vs control, last | vs baseline, last | Test coverage, selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 6 | 0.706 | 0.778 | | | | | 0.537 | | | 1.000 |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 1 | 0.729 | 0.706 | | | -0.072 | | 0.726 | | +0.189 | 1.000 |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 4 | 0.649 | 0.499 | | | -0.279 | | | | | 0.938 |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 3 | 0.663 | 0.583 | | | -0.195 | | | | | 1.000 |
| log-probability, τ 0.5, learned threshold | 0.5 | 4 | 0.652 | 0.510 | +0.011 | -0.196 | -0.268 | 0.5 | 0.733 | +0.007 | +0.196 | 0.938 |
| probability, τ 1, learned threshold | 0.5 | 3 | 0.663 | 0.583 | +0.000 | -0.122 | -0.195 | 0.5 | 0.726 | +0.000 | +0.189 | 1.000 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 4 | 0.571 | 0.470 | -0.029 | -0.236 | -0.308 | 0.5 | 0.682 | -0.044 | +0.144 | 0.875 |
| probability, τ 1, in-batch quantile | 0.5 | 4 | 0.571 | 0.499 | -0.084 | -0.206 | -0.279 | 0.5 | 0.617 | -0.109 | +0.079 | 0.875 |

### α = 0.2 (target coverage 0.8), per-step MLP, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 4 / 1 / 4 / 12 | 0.587 | 0.649 | 0.499 | 0.706 | 0.499 | 0.726 | | | 0.938 | 0.938 | 0.188 | 0.250 | 0.750 | 0.812 | 0.938 | | 0.726 |
| control, selected by the validation soft size of probability, τ 1 | | 3 / 1 / 4 / 12 | 0.506 | 0.663 | 0.583 | 0.706 | 0.499 | 0.726 | | | 1.000 | 0.938 | 0.250 | 0.250 | 0.688 | 0.938 | 0.938 | | 0.726 |
| log-probability, τ 0.5, learned threshold | 0.5 | 4 / 1 / 4 / 12 | 0.588 | 0.652 | 0.510 | 0.706 | 0.510 | 0.733 | +0.011 | +0.007 | 0.938 | 0.938 | 0.188 | 0.250 | 0.750 | 0.812 | 0.938 | 0.730 | 0.733 |
| log-probability, τ 0.5, learned threshold | 2 | 4 / 1 / 4 / 12 | 0.590 | 0.659 | 0.488 | 0.698 | 0.488 | 0.735 | -0.010 | +0.009 | 0.938 | 0.938 | 0.250 | 0.250 | 0.812 | 0.812 | 0.938 | 0.746 | 0.735 |
| probability, τ 1, learned threshold | 0.5 | 3 / 1 / 4 / 12 | 0.506 | 0.663 | 0.583 | 0.706 | 0.499 | 0.726 | +0.000 | +0.000 | 1.000 | 0.938 | 0.250 | 0.250 | 0.688 | 0.938 | 0.938 | 0.514 | 0.726 |
| probability, τ 1, learned threshold | 2 | 3 / 1 / 4 / 12 | 0.506 | 0.663 | 0.583 | 0.706 | 0.499 | 0.726 | +0.000 | +0.000 | 1.000 | 0.938 | 0.250 | 0.250 | 0.688 | 0.938 | 0.938 | 0.514 | 0.726 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 4 / 1 / 4 / 12 | 0.534 | 0.571 | 0.470 | 0.723 | 0.470 | 0.682 | -0.029 | -0.044 | 0.875 | 1.000 | 0.250 | 0.312 | 0.688 | 0.750 | 0.938 | 0.675 | 0.682 |
| log-probability, τ 0.5, in-batch quantile | 2 | 4 / 1 / 4 / 12 | 0.561 | 0.634 | 0.503 | 0.705 | 0.503 | 0.646 | +0.005 | -0.080 | 0.938 | 0.938 | 0.250 | 0.312 | 0.688 | 0.812 | 0.938 | 0.649 | 0.646 |
| probability, τ 1, in-batch quantile | 0.5 | 4 / 1 / 4 / 12 | 0.506 | 0.571 | 0.499 | 0.726 | 0.499 | 0.617 | -0.084 | -0.109 | 0.875 | 1.000 | 0.250 | 0.312 | 0.688 | 0.750 | 0.938 | 0.514 | 0.617 |
| probability, τ 1, in-batch quantile | 2 | 4 / 1 / 4 / 12 | 0.506 | 0.628 | 0.443 | 0.723 | 0.443 | 0.794 | -0.140 | +0.068 | 0.938 | 1.000 | 0.312 | 0.312 | 0.688 | 0.812 | 0.938 | 0.514 | 0.794 |

## α = 0.2 (target coverage 0.8), 1-layer Transformer, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control | vs control (headline) | vs baseline, best | Weight, last | Test rel. size, last | vs control, last | vs baseline, last | Test coverage, selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 2 | 0.522 | 0.505 | | | | | 0.569 | | | 0.812 |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 1 | 0.530 | 0.522 | | | +0.018 | | 0.740 | | +0.170 | 0.875 |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 4 | 0.498 | 0.484 | | | -0.021 | | | | | 0.875 |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 1 | 0.530 | 0.522 | | | +0.018 | | | | | 0.875 |
| log-probability, τ 0.5, learned threshold | 0.5 | 4 | 0.506 | 0.483 | -0.001 | -0.039 | -0.021 | 2 | 0.730 | -0.010 | +0.161 | 0.875 |
| probability, τ 1, learned threshold | 0.5 | 1 | 0.530 | 0.522 | +0.000 | +0.000 | +0.018 | 0.5 | 0.740 | +0.000 | +0.170 | 0.875 |
| log-probability, τ 0.5, in-batch quantile | 2 | 7 | 0.553 | 0.614 | +0.130 | +0.092 | +0.109 | 0.5 | 0.710 | -0.030 | +0.141 | 0.938 |
| probability, τ 1, in-batch quantile | 2 | 3 | 0.558 | 0.602 | +0.079 | +0.079 | +0.097 | 2 | 0.779 | +0.039 | +0.210 | 1.000 |

### α = 0.2 (target coverage 0.8), 1-layer Transformer, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 4 / 1 / 4 / 12 | 0.518 | 0.498 | 0.484 | 0.522 | 0.484 | 0.740 | | | 0.875 | 1.000 | 0.188 | 0.375 | 0.562 | 0.688 | 0.875 | | 0.740 |
| control, selected by the validation soft size of probability, τ 1 | | 1 / 1 / 4 / 12 | 0.507 | 0.530 | 0.522 | 0.522 | 0.484 | 0.740 | | | 0.875 | 1.000 | 0.250 | 0.375 | 0.688 | 0.750 | 0.875 | | 0.740 |
| log-probability, τ 0.5, learned threshold | 0.5 | 4 / 1 / 4 / 12 | 0.524 | 0.506 | 0.483 | 0.522 | 0.483 | 0.740 | -0.001 | +0.000 | 0.875 | 1.000 | 0.188 | 0.375 | 0.562 | 0.688 | 0.875 | 0.757 | 0.740 |
| log-probability, τ 0.5, learned threshold | 2 | 1 / 1 / 4 / 12 | 0.527 | 0.531 | 0.516 | 0.516 | 0.465 | 0.730 | +0.031 | -0.010 | 0.875 | 1.000 | 0.250 | 0.375 | 0.688 | 0.750 | 0.875 | 0.754 | 0.730 |
| probability, τ 1, learned threshold | 0.5 | 1 / 1 / 4 / 12 | 0.507 | 0.530 | 0.522 | 0.522 | 0.484 | 0.740 | +0.000 | +0.000 | 0.875 | 1.000 | 0.250 | 0.375 | 0.688 | 0.750 | 0.875 | 0.514 | 0.740 |
| probability, τ 1, learned threshold | 2 | 1 / 1 / 4 / 12 | 0.507 | 0.530 | 0.522 | 0.522 | 0.484 | 0.740 | +0.000 | +0.000 | 0.875 | 1.000 | 0.250 | 0.375 | 0.688 | 0.750 | 0.875 | 0.514 | 0.740 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 12 / 1 / 12 / 12 | 0.549 | 0.555 | 0.710 | 0.578 | 0.710 | 0.710 | +0.226 | -0.030 | 1.000 | 1.000 | 0.250 | 0.250 | 0.625 | 0.688 | 0.812 | 0.718 | 0.710 |
| log-probability, τ 0.5, in-batch quantile | 2 | 7 / 1 / 7 / 12 | 0.542 | 0.553 | 0.614 | 0.552 | 0.614 | 0.730 | +0.130 | -0.010 | 0.938 | 1.000 | 0.188 | 0.125 | 0.562 | 0.688 | 0.812 | 0.714 | 0.730 |
| probability, τ 1, in-batch quantile | 0.5 | 1 / 1 / 11 / 12 | 0.509 | 0.568 | 0.567 | 0.567 | 0.707 | 0.703 | +0.045 | -0.037 | 0.875 | 1.000 | 0.250 | 0.188 | 0.625 | 0.688 | 0.875 | 0.514 | 0.703 |
| probability, τ 1, in-batch quantile | 2 | 3 / 1 / 4 / 12 | 0.508 | 0.558 | 0.602 | 0.527 | 0.507 | 0.779 | +0.079 | +0.039 | 1.000 | 1.000 | 0.375 | 0.250 | 0.625 | 0.750 | 0.938 | 0.514 | 0.779 |

## Convergence

36 of 36 runs have a training loss that does not meet the 1% rule (relative change of the mean of the last 10% of epochs against the 10% before); the absolute change is given beside it, since a loss near zero can fail the relative rule on noise alone.

| Scorer | α | Arm | Weight | Epochs | Cls: first N | Cls: stays from N | Cls: rel. change, last 10% | Cls: abs. change, last 10% | Cls: converged (1% rule) | Size: first N | Size: stays from N | Size: rel. change, last 10% | Size: abs. change, last 10% | Size: converged (1% rule) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 0.1 | cross-entropy continued (control) |  | 12 | never | never | 25.69% | -0.0276 | **no** | not trained | | | |  |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 0.5 | 12 | never | never | 33.53% | -0.0347 | **no** | never | never | 4.10% | -0.0023 | **no** |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 2 | 12 | never | never | 8.74% | -0.0077 | **no** | never | never | 2.79% | -0.0016 | **no** |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 0.5 | 12 | never | never | 25.69% | -0.0276 | **no** | 11 | 11 | 0.31% | -0.0014 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 2 | 12 | never | never | 25.72% | -0.0276 | **no** | 11 | 11 | 0.31% | -0.0014 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | never | never | 80.30% | -0.1150 | **no** | never | never | 2.56% | +0.0010 | **no** |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 2 | 12 | never | never | 76.00% | -0.1182 | **no** | never | never | 5.01% | -0.0020 | **no** |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 0.5 | 12 | 11 | never | 82.37% | -0.1240 | **no** | never | never | 4.34% | +0.0143 | **no** |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 2 | 12 | never | never | 88.15% | -0.3379 | **no** | never | never | 5.79% | -0.0190 | **no** |
| per-step MLP | 0.2 | cross-entropy continued (control) |  | 12 | never | never | 25.69% | -0.0276 | **no** | not trained | | | |  |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 0.5 | 12 | never | never | 29.94% | -0.0313 | **no** | 11 | never | 4.49% | -0.0020 | **no** |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 2 | 12 | never | never | 28.02% | -0.0266 | **no** | 11 | never | 3.85% | -0.0017 | **no** |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 0.5 | 12 | never | never | 25.69% | -0.0276 | **no** | never | never | 1.57% | -0.0059 | **no** |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 2 | 12 | never | never | 25.72% | -0.0276 | **no** | never | never | 1.57% | -0.0059 | **no** |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | never | never | 80.30% | -0.1150 | **no** | never | never | 2.56% | +0.0010 | **no** |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 2 | 12 | never | never | 76.00% | -0.1182 | **no** | never | never | 5.01% | -0.0020 | **no** |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 0.5 | 12 | 11 | never | 82.37% | -0.1240 | **no** | never | never | 4.34% | +0.0143 | **no** |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 2 | 12 | never | never | 88.15% | -0.3379 | **no** | never | never | 5.79% | -0.0190 | **no** |
| 1-layer Transformer | 0.1 | cross-entropy continued (control) |  | 12 | never | never | 16.24% | -0.0012 | **no** | not trained | | | |  |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 0.5 | 12 | never | never | 16.34% | -0.0012 | **no** | never | never | 3.19% | -0.0016 | **no** |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 2 | 12 | never | never | 16.75% | -0.0014 | **no** | never | never | 3.16% | -0.0016 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 0.5 | 12 | never | never | 16.24% | -0.0012 | **no** | never | never | 1.22% | -0.0051 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 2 | 12 | never | never | 16.27% | -0.0012 | **no** | never | never | 1.22% | -0.0051 | **no** |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | never | never | 15.85% | -0.0038 | **no** | never | never | 1.61% | -0.0005 | **no** |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 2 | 12 | never | never | 23.47% | -0.0048 | **no** | 12 | 12 | 0.98% | -0.0003 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 0.5 | 12 | never | never | 29.64% | -0.0056 | **no** | 12 | 12 | 0.25% | -0.0007 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 2 | 12 | never | never | 68.27% | -0.0154 | **no** | 11 | 11 | 0.07% | -0.0002 | yes |
| 1-layer Transformer | 0.2 | cross-entropy continued (control) |  | 12 | never | never | 16.24% | -0.0012 | **no** | not trained | | | |  |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 0.5 | 12 | never | never | 16.20% | -0.0012 | **no** | 11 | never | 5.35% | -0.0022 | **no** |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 2 | 12 | never | never | 16.23% | -0.0013 | **no** | 11 | never | 5.32% | -0.0022 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 0.5 | 12 | never | never | 16.23% | -0.0012 | **no** | never | never | 2.58% | -0.0093 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 2 | 12 | never | never | 16.22% | -0.0012 | **no** | never | never | 2.58% | -0.0093 | **no** |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | never | never | 15.85% | -0.0038 | **no** | never | never | 1.61% | -0.0005 | **no** |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 2 | 12 | never | never | 23.47% | -0.0048 | **no** | 12 | 12 | 0.98% | -0.0003 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 0.5 | 12 | never | never | 29.64% | -0.0056 | **no** | 12 | 12 | 0.25% | -0.0007 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 2 | 12 | never | never | 68.27% | -0.0154 | **no** | 11 | 11 | 0.07% | -0.0002 | yes |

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
