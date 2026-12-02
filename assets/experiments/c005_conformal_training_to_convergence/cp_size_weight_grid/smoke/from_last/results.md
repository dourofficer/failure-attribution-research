# cp_size_weight_grid, start from the last checkpoint

Every run starts from the last epoch (12) of the cross-entropy run of the same scorer (cp_ce_converged) and trains for 12 more epochs, seed 0, all 10,000 training traces, with the regularisation of its scorer (per-step MLP: input dropout 0.5, weight decay 0.1; 1-layer Transformer: weight decay 0.5, input dropout 0.3). Fine-tunes: cross-entropy + weight × mean soft relative set size; the control continues with cross-entropy alone. Every run is trained and evaluated at its own α. Epochs count from 1 from the start of the fine-tune. Test: calibrated on the calibration split, evaluated on the test split. The baseline is read from `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/smoke/results.json`.

**Selection.** The selected epoch of a fine-tune is the one with the lowest validation soft set size of its own set-size loss (same space and temperature as in training), at the threshold calibrated on validation at the run's α with the two-fold protocol of the validation set size: the validation split is cut into the same two fixed halves, the threshold is calibrated on one half (split conformal), the soft size is taken on the other, both ways, and the two are averaged. The training threshold is not used: on a model that fits its training traces it is far too small for held-out traces. The control's headline epoch is the one with the lowest validation cross-entropy; beside it, for each loss, the control at the epoch with the lowest validation soft size of that loss (same protocol), so every fine-tune has a like-for-like control (*vs like-for-like control*). Secondary checkpoints of every run: lowest validation cross-entropy, lowest calibrated validation relative set size at α, last epoch. In the headline, the weight per loss and threshold method is chosen by the calibrated real validation relative set size of the selected checkpoint (the soft losses are not comparable across losses), and for the last-epoch columns by that of the last epoch; every weight is in the full tables and the figures. Differences are test relative set size minus that of the comparison (negative = smaller sets). *Soft size of its loss at the test threshold* is the run's own set-size loss at the calibrated test threshold, beside the real test relative set size.

## α = 0.1 (target coverage 0.9), per-step MLP, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control | vs control (headline) | vs baseline, best | Weight, last | Test rel. size, last | vs control, last | vs baseline, last | Test coverage, selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 6 | 1.000 | 0.892 | | | | | 0.903 | | | 1.000 |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 6 | 1.000 | 0.806 | | | -0.086 | | 0.698 | | -0.205 | 1.000 |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 12 | 1.000 | 0.698 | | | -0.194 | | | | | 1.000 |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 1 | 1.000 | 0.907 | | | +0.014 | | | | | 1.000 |
| log-probability, τ 0.5, learned threshold | 0.5 | 12 | 1.000 | 0.690 | -0.008 | -0.116 | -0.202 | 0.5 | 0.690 | -0.008 | -0.213 | 1.000 |
| probability, τ 1, learned threshold | 0.5 | 1 | 1.000 | 0.907 | +0.000 | +0.101 | +0.014 | 0.5 | 0.698 | +0.000 | -0.205 | 1.000 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 10 | 1.000 | 0.818 | +0.120 | +0.012 | -0.075 | 0.5 | 0.803 | +0.105 | -0.100 | 1.000 |
| probability, τ 1, in-batch quantile | 0.5 | 1 | 1.000 | 0.914 | +0.007 | +0.108 | +0.021 | 0.5 | 0.851 | +0.153 | -0.052 | 1.000 |

### α = 0.1 (target coverage 0.9), per-step MLP, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 12 / 6 / 1 / 12 | 0.996 | 1.000 | 0.698 | 0.806 | 0.907 | 0.698 | | | 1.000 | 1.000 | 0.375 | 0.375 | 0.562 | 0.812 | 0.875 | | 0.698 |
| control, selected by the validation soft size of probability, τ 1 | | 1 / 6 / 1 / 12 | 1.000 | 1.000 | 0.907 | 0.806 | 0.907 | 0.698 | | | 1.000 | 1.000 | 0.250 | 0.375 | 0.688 | 0.875 | 0.938 | | 0.698 |
| log-probability, τ 0.5, learned threshold | 0.5 | 12 / 6 / 1 / 12 | 0.996 | 1.000 | 0.690 | 0.806 | 0.907 | 0.690 | -0.008 | -0.008 | 1.000 | 1.000 | 0.312 | 0.312 | 0.562 | 0.812 | 0.875 | 0.703 | 0.690 |
| log-probability, τ 0.5, learned threshold | 2 | 12 / 6 / 1 / 12 | 0.997 | 1.000 | 0.679 | 0.806 | 0.907 | 0.679 | -0.020 | -0.020 | 1.000 | 1.000 | 0.250 | 0.250 | 0.625 | 0.812 | 0.875 | 0.683 | 0.679 |
| probability, τ 1, learned threshold | 0.5 | 1 / 6 / 1 / 12 | 1.000 | 1.000 | 0.907 | 0.806 | 0.907 | 0.698 | +0.000 | +0.000 | 1.000 | 1.000 | 0.250 | 0.375 | 0.688 | 0.875 | 0.938 | 0.514 | 0.698 |
| probability, τ 1, learned threshold | 2 | 1 / 6 / 1 / 12 | 1.000 | 1.000 | 0.907 | 0.806 | 0.907 | 0.694 | +0.000 | -0.004 | 1.000 | 1.000 | 0.250 | 0.312 | 0.688 | 0.875 | 0.938 | 0.514 | 0.694 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 10 / 4 / 1 / 12 | 0.997 | 1.000 | 0.818 | 0.928 | 0.934 | 0.803 | +0.120 | +0.105 | 1.000 | 1.000 | 0.188 | 0.312 | 0.625 | 0.688 | 0.812 | 0.788 | 0.803 |
| log-probability, τ 0.5, in-batch quantile | 2 | 12 / 5 / 1 / 12 | 0.993 | 1.000 | 0.808 | 0.762 | 0.917 | 0.808 | +0.110 | +0.110 | 1.000 | 1.000 | 0.250 | 0.250 | 0.562 | 0.625 | 0.750 | 0.815 | 0.808 |
| probability, τ 1, in-batch quantile | 0.5 | 1 / 5 / 1 / 12 | 1.000 | 1.000 | 0.914 | 0.781 | 0.914 | 0.851 | +0.007 | +0.153 | 1.000 | 1.000 | 0.250 | 0.250 | 0.688 | 0.875 | 0.938 | 0.514 | 0.851 |
| probability, τ 1, in-batch quantile | 2 | 1 / 5 / 1 / 12 | 1.000 | 1.000 | 0.907 | 0.735 | 0.907 | 0.661 | +0.000 | -0.037 | 1.000 | 1.000 | 0.250 | 0.312 | 0.625 | 0.875 | 0.938 | 0.514 | 0.661 |

## α = 0.1 (target coverage 0.9), 1-layer Transformer, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control | vs control (headline) | vs baseline, best | Weight, last | Test rel. size, last | vs control, last | vs baseline, last | Test coverage, selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 2 | 1.000 | 0.879 | | | | | 0.797 | | | 1.000 |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 2 | 1.000 | 0.843 | | | -0.037 | | 0.859 | | +0.062 | 1.000 |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 12 | 1.000 | 0.859 | | | -0.020 | | | | | 1.000 |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 1 | 1.000 | 0.857 | | | -0.023 | | | | | 1.000 |
| log-probability, τ 0.5, learned threshold | 0.5 | 12 | 1.000 | 0.859 | +0.000 | +0.017 | -0.020 | 0.5 | 0.859 | +0.000 | +0.062 | 1.000 |
| probability, τ 1, learned threshold | 0.5 | 1 | 1.000 | 0.857 | +0.000 | +0.014 | -0.023 | 0.5 | 0.859 | +0.000 | +0.062 | 1.000 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | 1.000 | 0.833 | -0.026 | -0.010 | -0.047 | 0.5 | 0.833 | -0.026 | +0.036 | 1.000 |
| probability, τ 1, in-batch quantile | 0.5 | 1 | 1.000 | 0.883 | +0.026 | +0.040 | +0.003 | 0.5 | 0.850 | -0.010 | +0.053 | 1.000 |

### α = 0.1 (target coverage 0.9), 1-layer Transformer, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 12 / 2 / 1 / 12 | 0.998 | 1.000 | 0.859 | 0.843 | 0.857 | 0.859 | | | 1.000 | 1.000 | 0.250 | 0.250 | 0.562 | 0.812 | 0.875 | | 0.859 |
| control, selected by the validation soft size of probability, τ 1 | | 1 / 2 / 1 / 12 | 1.000 | 1.000 | 0.857 | 0.843 | 0.857 | 0.859 | | | 1.000 | 1.000 | 0.188 | 0.250 | 0.625 | 0.625 | 0.875 | | 0.859 |
| log-probability, τ 0.5, learned threshold | 0.5 | 12 / 2 / 1 / 12 | 0.998 | 1.000 | 0.859 | 0.846 | 0.857 | 0.859 | +0.000 | +0.000 | 1.000 | 1.000 | 0.250 | 0.250 | 0.625 | 0.812 | 0.875 | 0.854 | 0.859 |
| log-probability, τ 0.5, learned threshold | 2 | 11 / 2 / 1 / 12 | 0.998 | 1.000 | 0.874 | 0.846 | 0.857 | 0.855 | +0.015 | -0.004 | 1.000 | 1.000 | 0.250 | 0.250 | 0.562 | 0.750 | 0.875 | 0.851 | 0.855 |
| probability, τ 1, learned threshold | 0.5 | 1 / 2 / 1 / 12 | 1.000 | 1.000 | 0.857 | 0.843 | 0.857 | 0.859 | +0.000 | +0.000 | 1.000 | 1.000 | 0.188 | 0.250 | 0.625 | 0.625 | 0.875 | 0.514 | 0.859 |
| probability, τ 1, learned threshold | 2 | 1 / 2 / 1 / 12 | 1.000 | 1.000 | 0.857 | 0.843 | 0.857 | 0.859 | +0.000 | +0.000 | 1.000 | 1.000 | 0.188 | 0.250 | 0.625 | 0.625 | 0.875 | 0.514 | 0.859 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 12 / 1 / 1 / 12 | 0.997 | 1.000 | 0.833 | 0.890 | 0.890 | 0.833 | -0.026 | -0.026 | 1.000 | 1.000 | 0.188 | 0.188 | 0.562 | 0.688 | 0.875 | 0.818 | 0.833 |
| log-probability, τ 0.5, in-batch quantile | 2 | 12 / 1 / 1 / 12 | 0.998 | 1.000 | 0.745 | 0.886 | 0.886 | 0.745 | -0.114 | -0.114 | 1.000 | 1.000 | 0.188 | 0.188 | 0.625 | 0.750 | 0.875 | 0.758 | 0.745 |
| probability, τ 1, in-batch quantile | 0.5 | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.883 | 0.883 | 0.883 | 0.850 | +0.026 | -0.010 | 1.000 | 1.000 | 0.188 | 0.375 | 0.625 | 0.688 | 0.875 | 0.514 | 0.850 |
| probability, τ 1, in-batch quantile | 2 | 1 / 1 / 1 / 12 | 1.000 | 1.000 | 0.860 | 0.860 | 0.860 | 0.915 | +0.003 | +0.055 | 1.000 | 1.000 | 0.188 | 0.312 | 0.562 | 0.688 | 0.875 | 0.514 | 0.915 |

## α = 0.2 (target coverage 0.8), per-step MLP, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control | vs control (headline) | vs baseline, best | Weight, last | Test rel. size, last | vs control, last | vs baseline, last | Test coverage, selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 6 | 0.706 | 0.778 | | | | | 0.537 | | | 1.000 |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 6 | 0.522 | 0.717 | | | -0.061 | | 0.647 | | +0.110 | 0.875 |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 4 | 0.536 | 0.679 | | | -0.099 | | | | | 0.938 |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 4 | 0.536 | 0.679 | | | -0.099 | | | | | 0.938 |
| log-probability, τ 0.5, learned threshold | 0.5 | 4 | 0.536 | 0.679 | +0.000 | -0.038 | -0.099 | 2 | 0.633 | -0.014 | +0.095 | 0.938 |
| probability, τ 1, learned threshold | 0.5 | 4 | 0.536 | 0.679 | +0.000 | -0.038 | -0.099 | 0.5 | 0.647 | +0.000 | +0.110 | 0.938 |
| log-probability, τ 0.5, in-batch quantile | 2 | 9 | 0.530 | 0.729 | +0.050 | +0.013 | -0.049 | 2 | 0.750 | +0.103 | +0.212 | 0.875 |
| probability, τ 1, in-batch quantile | 2 | 4 | 0.537 | 0.649 | -0.030 | -0.068 | -0.129 | 0.5 | 0.757 | +0.110 | +0.220 | 0.938 |

### α = 0.2 (target coverage 0.8), per-step MLP, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 4 / 6 / 6 / 12 | 0.504 | 0.536 | 0.679 | 0.717 | 0.717 | 0.647 | | | 0.938 | 1.000 | 0.312 | 0.375 | 0.750 | 0.875 | 0.938 | | 0.647 |
| control, selected by the validation soft size of probability, τ 1 | | 4 / 6 / 6 / 12 | 0.510 | 0.536 | 0.679 | 0.717 | 0.717 | 0.647 | | | 0.938 | 1.000 | 0.312 | 0.375 | 0.750 | 0.875 | 0.938 | | 0.647 |
| log-probability, τ 0.5, learned threshold | 0.5 | 4 / 6 / 8 / 12 | 0.505 | 0.536 | 0.679 | 0.720 | 0.750 | 0.643 | +0.000 | -0.004 | 0.938 | 1.000 | 0.312 | 0.312 | 0.750 | 0.875 | 0.938 | 0.645 | 0.643 |
| log-probability, τ 0.5, learned threshold | 2 | 4 / 6 / 8 / 12 | 0.510 | 0.536 | 0.675 | 0.728 | 0.750 | 0.633 | -0.004 | -0.014 | 0.938 | 1.000 | 0.312 | 0.250 | 0.750 | 0.875 | 0.938 | 0.631 | 0.633 |
| probability, τ 1, learned threshold | 0.5 | 4 / 6 / 8 / 12 | 0.510 | 0.536 | 0.679 | 0.717 | 0.757 | 0.647 | +0.000 | +0.000 | 0.938 | 1.000 | 0.312 | 0.375 | 0.750 | 0.875 | 0.938 | 0.514 | 0.647 |
| probability, τ 1, learned threshold | 2 | 4 / 6 / 8 / 12 | 0.510 | 0.536 | 0.679 | 0.717 | 0.753 | 0.643 | +0.000 | -0.004 | 0.938 | 1.000 | 0.312 | 0.312 | 0.750 | 0.875 | 0.938 | 0.514 | 0.643 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 11 / 4 / 11 / 12 | 0.628 | 0.624 | 0.714 | 0.619 | 0.714 | 0.734 | +0.035 | +0.088 | 0.938 | 1.000 | 0.312 | 0.312 | 0.562 | 0.688 | 0.812 | 0.722 | 0.734 |
| log-probability, τ 0.5, in-batch quantile | 2 | 9 / 5 / 9 / 12 | 0.547 | 0.530 | 0.729 | 0.750 | 0.729 | 0.750 | +0.050 | +0.103 | 0.875 | 1.000 | 0.312 | 0.250 | 0.500 | 0.562 | 0.688 | 0.735 | 0.750 |
| probability, τ 1, in-batch quantile | 0.5 | 4 / 5 / 10 / 12 | 0.512 | 0.647 | 0.696 | 0.743 | 0.772 | 0.757 | +0.018 | +0.110 | 0.938 | 1.000 | 0.250 | 0.250 | 0.625 | 0.812 | 0.938 | 0.514 | 0.757 |
| probability, τ 1, in-batch quantile | 2 | 4 / 5 / 6 / 12 | 0.511 | 0.537 | 0.649 | 0.647 | 0.685 | 0.604 | -0.030 | -0.043 | 0.938 | 0.875 | 0.250 | 0.312 | 0.812 | 0.875 | 0.938 | 0.514 | 0.604 |

## α = 0.2 (target coverage 0.8), 1-layer Transformer, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control | vs control (headline) | vs baseline, best | Weight, last | Test rel. size, last | vs control, last | vs baseline, last | Test coverage, selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 2 | 0.522 | 0.505 | | | | | 0.569 | | | 0.812 |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 2 | 0.539 | 0.803 | | | +0.298 | | 0.618 | | +0.049 | 1.000 |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 1 | 0.519 | 0.724 | | | +0.219 | | | | | 1.000 |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 2 | 0.539 | 0.803 | | | +0.298 | | | | | 1.000 |
| log-probability, τ 0.5, learned threshold | 2 | 2 | 0.527 | 0.814 | +0.091 | +0.011 | +0.309 | 0.5 | 0.600 | -0.018 | +0.030 | 1.000 |
| probability, τ 1, learned threshold | 0.5 | 2 | 0.539 | 0.803 | +0.000 | +0.000 | +0.298 | 0.5 | 0.614 | -0.003 | +0.045 | 1.000 |
| log-probability, τ 0.5, in-batch quantile | 2 | 1 | 0.435 | 0.764 | +0.041 | -0.039 | +0.259 | 2 | 0.714 | +0.096 | +0.144 | 1.000 |
| probability, τ 1, in-batch quantile | 0.5 | 1 | 0.451 | 0.776 | -0.027 | -0.027 | +0.271 | 0.5 | 0.780 | +0.162 | +0.211 | 1.000 |

### α = 0.2 (target coverage 0.8), 1-layer Transformer, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 1 / 2 / 1 / 12 | 0.499 | 0.519 | 0.724 | 0.803 | 0.724 | 0.618 | | | 1.000 | 0.812 | 0.188 | 0.250 | 0.625 | 0.625 | 0.875 | | 0.618 |
| control, selected by the validation soft size of probability, τ 1 | | 2 / 2 / 1 / 12 | 0.509 | 0.539 | 0.803 | 0.803 | 0.724 | 0.618 | | | 1.000 | 0.812 | 0.188 | 0.250 | 0.500 | 0.750 | 0.875 | | 0.618 |
| log-probability, τ 0.5, learned threshold | 0.5 | 1 / 2 / 1 / 12 | 0.500 | 0.527 | 0.720 | 0.807 | 0.720 | 0.600 | -0.003 | -0.018 | 1.000 | 0.812 | 0.188 | 0.250 | 0.625 | 0.625 | 0.875 | 0.598 | 0.600 |
| log-probability, τ 0.5, learned threshold | 2 | 2 / 2 / 2 / 12 | 0.502 | 0.527 | 0.814 | 0.814 | 0.814 | 0.636 | +0.091 | +0.018 | 1.000 | 0.938 | 0.188 | 0.250 | 0.500 | 0.750 | 0.875 | 0.641 | 0.636 |
| probability, τ 1, learned threshold | 0.5 | 2 / 2 / 1 / 12 | 0.508 | 0.539 | 0.803 | 0.803 | 0.724 | 0.614 | +0.000 | -0.003 | 1.000 | 0.812 | 0.188 | 0.250 | 0.500 | 0.750 | 0.875 | 0.514 | 0.614 |
| probability, τ 1, learned threshold | 2 | 2 / 2 / 1 / 12 | 0.508 | 0.539 | 0.803 | 0.803 | 0.724 | 0.611 | +0.000 | -0.007 | 1.000 | 0.812 | 0.188 | 0.250 | 0.500 | 0.750 | 0.875 | 0.514 | 0.611 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 1 / 1 / 1 / 12 | 0.459 | 0.449 | 0.768 | 0.768 | 0.768 | 0.516 | +0.044 | -0.102 | 0.938 | 0.938 | 0.188 | 0.188 | 0.562 | 0.750 | 0.938 | 0.523 | 0.516 |
| log-probability, τ 0.5, in-batch quantile | 2 | 1 / 1 / 1 / 12 | 0.439 | 0.435 | 0.764 | 0.764 | 0.764 | 0.714 | +0.041 | +0.096 | 1.000 | 1.000 | 0.188 | 0.188 | 0.625 | 0.625 | 0.875 | 0.715 | 0.714 |
| probability, τ 1, in-batch quantile | 0.5 | 1 / 1 / 1 / 12 | 0.509 | 0.451 | 0.776 | 0.776 | 0.776 | 0.780 | -0.027 | +0.162 | 1.000 | 0.938 | 0.188 | 0.375 | 0.625 | 0.688 | 0.875 | 0.514 | 0.780 |
| probability, τ 1, in-batch quantile | 2 | 2 / 1 / 1 / 12 | 0.510 | 0.716 | 0.727 | 0.745 | 0.745 | 0.653 | -0.076 | +0.035 | 1.000 | 1.000 | 0.188 | 0.312 | 0.438 | 0.812 | 0.875 | 0.514 | 0.653 |

## Convergence

36 of 36 runs have a training loss that does not meet the 1% rule (relative change of the mean of the last 10% of epochs against the 10% before); the absolute change is given beside it, since a loss near zero can fail the relative rule on noise alone.

| Scorer | α | Arm | Weight | Epochs | Cls: first N | Cls: stays from N | Cls: rel. change, last 10% | Cls: abs. change, last 10% | Cls: converged (1% rule) | Size: first N | Size: stays from N | Size: rel. change, last 10% | Size: abs. change, last 10% | Size: converged (1% rule) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 0.1 | cross-entropy continued (control) |  | 12 | never | never | 153.17% | +0.0034 | **no** | not trained | | | |  |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 0.5 | 12 | never | never | 192.75% | +0.0042 | **no** | never | never | 3.11% | -0.0009 | **no** |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 2 | 12 | never | never | 359.84% | +0.0076 | **no** | never | never | 3.65% | -0.0011 | **no** |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 0.5 | 12 | never | never | 157.96% | +0.0035 | **no** | 10 | 10 | 0.41% | -0.0012 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 2 | 12 | never | never | 169.72% | +0.0037 | **no** | 10 | 10 | 0.41% | -0.0012 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | never | never | 64.07% | -0.0288 | **no** | 10 | never | 2.74% | +0.0008 | **no** |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 2 | 12 | never | never | 37.59% | -0.0041 | **no** | 12 | 12 | 0.97% | +0.0003 | yes |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 0.5 | 12 | never | never | 3.59% | +0.0003 | **no** | never | never | 3.80% | +0.0108 | **no** |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 2 | 12 | never | never | 347.23% | +0.0265 | **no** | 10 | 10 | 0.04% | +0.0001 | yes |
| per-step MLP | 0.2 | cross-entropy continued (control) |  | 12 | never | never | 153.17% | +0.0034 | **no** | not trained | | | |  |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 0.5 | 12 | never | never | 193.41% | +0.0042 | **no** | never | never | 4.24% | -0.0013 | **no** |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 2 | 12 | never | never | 364.08% | +0.0077 | **no** | never | never | 4.78% | -0.0014 | **no** |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 0.5 | 12 | never | never | 158.07% | +0.0035 | **no** | 10 | never | 1.15% | -0.0033 | **no** |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 2 | 12 | never | never | 170.11% | +0.0037 | **no** | 10 | never | 1.24% | -0.0036 | **no** |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | never | never | 64.07% | -0.0288 | **no** | 10 | never | 2.74% | +0.0008 | **no** |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 2 | 12 | never | never | 37.59% | -0.0041 | **no** | 12 | 12 | 0.97% | +0.0003 | yes |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 0.5 | 12 | never | never | 3.59% | +0.0003 | **no** | never | never | 3.80% | +0.0108 | **no** |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 2 | 12 | never | never | 347.23% | +0.0265 | **no** | 10 | 10 | 0.04% | +0.0001 | yes |
| 1-layer Transformer | 0.1 | cross-entropy continued (control) |  | 12 | never | never | 35.84% | +0.0008 | **no** | not trained | | | |  |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 0.5 | 12 | never | never | 95.36% | +0.0023 | **no** | never | never | 1.40% | -0.0004 | **no** |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 2 | 12 | never | never | 331.22% | +0.0088 | **no** | never | never | 1.52% | -0.0005 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 0.5 | 12 | never | never | 42.12% | +0.0010 | **no** | 12 | 12 | 0.26% | +0.0007 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 2 | 12 | never | never | 59.98% | +0.0014 | **no** | 12 | 12 | 0.26% | +0.0007 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | never | never | 24.22% | -0.0007 | **no** | never | never | 7.91% | -0.0025 | **no** |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 2 | 12 | never | never | 21.47% | +0.0002 | **no** | never | never | 1.76% | -0.0005 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 0.5 | 12 | never | never | 88.72% | -0.0479 | **no** | 12 | 12 | 0.06% | +0.0002 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 2 | 12 | never | never | 124.86% | +0.0016 | **no** | 10 | never | 9.10% | -0.0289 | **no** |
| 1-layer Transformer | 0.2 | cross-entropy continued (control) |  | 12 | never | never | 35.84% | +0.0008 | **no** | not trained | | | |  |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 0.5 | 12 | never | never | 94.97% | +0.0023 | **no** | 10 | never | 1.56% | -0.0005 | **no** |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 2 | 12 | never | never | 328.08% | +0.0087 | **no** | 10 | never | 1.68% | -0.0005 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 0.5 | 12 | never | never | 41.96% | +0.0010 | **no** | 10 | 10 | 0.13% | +0.0004 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 2 | 12 | never | never | 59.10% | +0.0014 | **no** | 10 | 10 | 0.13% | +0.0004 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.5 | 12 | never | never | 24.22% | -0.0007 | **no** | never | never | 7.91% | -0.0025 | **no** |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 2 | 12 | never | never | 21.47% | +0.0002 | **no** | never | never | 1.76% | -0.0005 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 0.5 | 12 | never | never | 88.72% | -0.0479 | **no** | 12 | 12 | 0.06% | +0.0002 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 2 | 12 | never | never | 124.86% | +0.0016 | **no** | 10 | never | 9.10% | -0.0289 | **no** |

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
