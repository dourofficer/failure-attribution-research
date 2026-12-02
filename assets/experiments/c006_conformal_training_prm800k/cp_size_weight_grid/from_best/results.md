# cp_size_weight_grid on PRM800K, start from the best checkpoint

Every run starts from the epoch of lowest validation cross-entropy of the cross-entropy run of the same scorer (the same checkpoint for every α) (cp_ce_converged, `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged`) and trains for 150 more epochs with a fresh AdamW state (2 warm-up epochs), seed 0, batch 256, on all training traces (train_cls, train_size), with the optimiser settings of its scorer (per-step MLP: learning rate 0.0001, step schedule, weight decay 0.1, input dropout 0.3; 1-layer Transformer: learning rate 0.0001, step schedule, weight decay 0.1, input dropout 0.3). Fine-tunes: cross-entropy + weight × mean soft relative set size; the control continues with cross-entropy alone. Every run is trained and evaluated at its own α. Epochs count from 1 from the start of the fine-tune. Test: calibrated on the calibration split, evaluated on the test split. The baseline is the cross-entropy run the fine-tunes start from, evaluated from its saved logits at its epoch of lowest validation cross-entropy and at its last epoch.

**Selection.** The selected epoch of a fine-tune is the one with the lowest validation soft set size of its own set-size loss (same space and temperature as in training), at the threshold calibrated on validation at the run's α with the two-fold protocol of the validation set size: the validation split is cut into the same two fixed halves, the threshold is calibrated on one half (split conformal), the soft size is taken on the other, both ways, and the two are averaged. The training threshold is not used: on a model that fits its training traces it is far too small for held-out traces. The control's headline epoch is the one with the lowest validation cross-entropy; beside it, for each loss, the control at the epoch with the lowest validation soft size of that loss (same protocol), so every fine-tune has a like-for-like control (*vs like-for-like control*). Secondary checkpoints of every run: lowest validation cross-entropy, lowest calibrated validation relative set size at α, last epoch. In the headline, the weight per loss and threshold method is chosen by the calibrated real validation relative set size of the selected checkpoint (the soft losses are not comparable across losses), and for the last-epoch columns by that of the last epoch; every weight is in the full tables and the figures. Differences are test relative set size minus that of the comparison (negative = smaller sets). *Soft size of its loss at the test threshold* is the run's own set-size loss at the calibrated test threshold, beside the real test relative set size.

**Intervals.** Several traces share a problem, so intervals come from a bootstrap over problems, not traces: 1000 resamples of the 1000 test problems (5356 traces), threshold calibrated once on the whole calibration split; seed fixed, the same resamples for every checkpoint (paired). Coverage intervals are 95% percentile intervals; the intervals of the differences against a control are paired (the same resampled problems for both checkpoints). The point values are those of the whole calibration and test splits. Differences against the baseline have no interval.

## α = 0.05 (target coverage 0.95), per-step MLP, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 14 / 500 | 0.537 | 0.537 | | | | 0.948 [0.942, 0.954] | | 0.633 | | | 0.951 [0.945, 0.957] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 1 | 0.542 | 0.530 | | | -0.006 | 0.947 [0.941, 0.953] | | 0.568 | | -0.065 | 0.949 [0.943, 0.955] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 17 | 0.532 | 0.533 | | | -0.004 | 0.948 [0.942, 0.954] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 0.1 | | 5 | 0.536 | 0.541 | | | +0.004 | 0.952 [0.946, 0.957] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 2 | 0.534 | 0.534 | | | -0.002 | 0.950 [0.944, 0.956] | | | | | |
| log-probability, τ 0.5, learned threshold | 0.5 | 13 | 0.525 | 0.535 | +0.001 [-0.002, +0.004] | +0.004 [+0.001, +0.007] | -0.002 | 0.952 [0.946, 0.958] | 0.75 | 0.564 | -0.004 [-0.007, -0.001] | -0.069 | 0.950 [0.944, 0.956] |
| probability, τ 0.1, learned threshold | 0.1 | 12 | 0.531 | 0.530 | -0.011 [-0.014, -0.009] | -0.001 [-0.003, +0.002] | -0.007 | 0.950 [0.944, 0.955] | 0.25 | 0.585 | +0.017 [+0.015, +0.019] | -0.048 | 0.951 [0.944, 0.957] |
| probability, τ 1, learned threshold | 0.5 | 2 | 0.532 | 0.535 | +0.001 [-0.000, +0.002] | +0.005 [+0.003, +0.006] | -0.002 | 0.951 [0.945, 0.956] | 2 | 0.585 | +0.017 [+0.015, +0.019] | -0.048 | 0.951 [0.945, 0.957] |
| log-probability, τ 0.5, in-batch quantile | 1.25 | 49 | 0.531 | 0.536 | +0.003 [-0.001, +0.006] | +0.006 [+0.002, +0.009] | -0.001 | 0.949 [0.943, 0.955] | 0.75 | 0.544 | -0.024 [-0.029, -0.019] | -0.088 | 0.951 [0.946, 0.957] |
| probability, τ 0.1, in-batch quantile | 2 | 26 | 0.533 | 0.550 | +0.009 [+0.005, +0.012] | +0.019 [+0.015, +0.023] | +0.013 | 0.952 [0.946, 0.958] | 2 | 0.552 | -0.016 [-0.019, -0.012] | -0.080 | 0.952 [0.946, 0.958] |
| probability, τ 1, in-batch quantile | 0.75 | 2 | 0.536 | 0.539 | +0.005 [+0.003, +0.006] | +0.008 [+0.007, +0.010] | +0.002 | 0.950 [0.943, 0.955] | 0.1 | 0.556 | -0.012 [-0.015, -0.009] | -0.077 | 0.951 [0.945, 0.957] |

### α = 0.05 (target coverage 0.95), per-step MLP, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 17 / 1 / 13 / 150 | 0.528 | 0.532 | 0.533 | 0.530 | 0.540 | 0.568 | | | 0.948 | 0.949 | 0.435 | 0.410 | 0.718 | 0.842 | 0.929 | | 0.568 |
| control, selected by the validation soft size of probability, τ 0.1 | | 5 / 1 / 13 / 150 | 0.578 | 0.536 | 0.541 | 0.530 | 0.540 | 0.568 | | | 0.952 | 0.949 | 0.438 | 0.410 | 0.720 | 0.847 | 0.929 | | 0.568 |
| control, selected by the validation soft size of probability, τ 1 | | 2 / 1 / 13 / 150 | 0.513 | 0.534 | 0.534 | 0.530 | 0.540 | 0.568 | | | 0.950 | 0.949 | 0.441 | 0.410 | 0.715 | 0.846 | 0.929 | | 0.568 |
| log-probability, τ 0.5, learned threshold | 0.1 | 12 / 2 / 12 / 150 | 0.527 | 0.530 | 0.527 | 0.534 | 0.527 | 0.581 | -0.007 | +0.013 | 0.949 | 0.951 | 0.438 | 0.408 | 0.720 | 0.844 | 0.926 | 0.577 | 0.581 |
| log-probability, τ 0.5, learned threshold | 0.25 | 13 / 2 / 13 / 150 | 0.527 | 0.528 | 0.540 | 0.530 | 0.540 | 0.575 | +0.006 | +0.007 | 0.953 | 0.951 | 0.441 | 0.408 | 0.720 | 0.844 | 0.928 | 0.572 | 0.575 |
| log-probability, τ 0.5, learned threshold | 0.5 | 13 / 1 / 13 / 150 | 0.524 | 0.525 | 0.535 | 0.530 | 0.535 | 0.569 | +0.001 | +0.001 | 0.952 | 0.951 | 0.440 | 0.409 | 0.720 | 0.844 | 0.927 | 0.567 | 0.569 |
| log-probability, τ 0.5, learned threshold | 0.75 | 13 / 1 / 13 / 150 | 0.527 | 0.527 | 0.537 | 0.533 | 0.537 | 0.564 | +0.003 | -0.004 | 0.953 | 0.950 | 0.439 | 0.411 | 0.719 | 0.843 | 0.927 | 0.563 | 0.564 |
| log-probability, τ 0.5, learned threshold | 1 | 18 / 1 / 18 / 150 | 0.530 | 0.530 | 0.535 | 0.534 | 0.535 | 0.562 | +0.002 | -0.006 | 0.951 | 0.952 | 0.437 | 0.412 | 0.718 | 0.842 | 0.928 | 0.562 | 0.562 |
| log-probability, τ 0.5, learned threshold | 1.25 | 18 / 1 / 18 / 150 | 0.529 | 0.529 | 0.531 | 0.536 | 0.531 | 0.568 | -0.002 | -0.000 | 0.950 | 0.953 | 0.437 | 0.414 | 0.720 | 0.841 | 0.927 | 0.568 | 0.568 |
| log-probability, τ 0.5, learned threshold | 1.5 | 18 / 1 / 18 / 150 | 0.534 | 0.533 | 0.531 | 0.536 | 0.531 | 0.564 | -0.003 | -0.004 | 0.949 | 0.951 | 0.437 | 0.417 | 0.719 | 0.842 | 0.928 | 0.566 | 0.564 |
| log-probability, τ 0.5, learned threshold | 2 | 21 / 1 / 21 / 150 | 0.537 | 0.534 | 0.532 | 0.533 | 0.532 | 0.560 | -0.001 | -0.009 | 0.952 | 0.950 | 0.437 | 0.418 | 0.715 | 0.839 | 0.927 | 0.561 | 0.560 |
| probability, τ 0.1, learned threshold | 0.1 | 12 / 2 / 12 / 150 | 0.577 | 0.531 | 0.530 | 0.534 | 0.530 | 0.586 | -0.011 | +0.017 | 0.950 | 0.951 | 0.439 | 0.408 | 0.719 | 0.844 | 0.926 | 0.581 | 0.586 |
| probability, τ 0.1, learned threshold | 0.25 | 12 / 2 / 12 / 150 | 0.578 | 0.532 | 0.529 | 0.533 | 0.529 | 0.585 | -0.012 | +0.017 | 0.950 | 0.951 | 0.438 | 0.408 | 0.719 | 0.844 | 0.926 | 0.581 | 0.585 |
| probability, τ 0.1, learned threshold | 0.5 | 12 / 2 / 9 / 150 | 0.578 | 0.533 | 0.530 | 0.530 | 0.532 | 0.585 | -0.011 | +0.017 | 0.950 | 0.951 | 0.439 | 0.409 | 0.719 | 0.844 | 0.926 | 0.581 | 0.585 |
| probability, τ 0.1, learned threshold | 0.75 | 12 / 2 / 9 / 150 | 0.578 | 0.534 | 0.532 | 0.530 | 0.533 | 0.586 | -0.009 | +0.018 | 0.950 | 0.951 | 0.439 | 0.409 | 0.719 | 0.844 | 0.926 | 0.580 | 0.586 |
| probability, τ 0.1, learned threshold | 1 | 12 / 2 / 12 / 150 | 0.578 | 0.533 | 0.534 | 0.531 | 0.534 | 0.585 | -0.007 | +0.017 | 0.950 | 0.951 | 0.439 | 0.409 | 0.719 | 0.844 | 0.926 | 0.580 | 0.585 |
| probability, τ 0.1, learned threshold | 1.25 | 12 / 2 / 13 / 150 | 0.578 | 0.535 | 0.533 | 0.532 | 0.542 | 0.585 | -0.007 | +0.017 | 0.950 | 0.951 | 0.439 | 0.409 | 0.719 | 0.844 | 0.926 | 0.580 | 0.585 |
| probability, τ 0.1, learned threshold | 1.5 | 12 / 2 / 13 / 150 | 0.578 | 0.537 | 0.533 | 0.533 | 0.543 | 0.587 | -0.008 | +0.019 | 0.950 | 0.951 | 0.439 | 0.410 | 0.719 | 0.845 | 0.926 | 0.579 | 0.587 |
| probability, τ 0.1, learned threshold | 2 | 144 / 2 / 13 / 150 | 0.578 | 0.582 | 0.587 | 0.535 | 0.546 | 0.588 | +0.046 | +0.020 | 0.950 | 0.950 | 0.411 | 0.409 | 0.700 | 0.826 | 0.921 | 0.579 | 0.588 |
| probability, τ 1, learned threshold | 0.1 | 2 / 2 / 12 / 150 | 0.513 | 0.532 | 0.535 | 0.535 | 0.531 | 0.584 | +0.001 | +0.016 | 0.951 | 0.951 | 0.438 | 0.409 | 0.716 | 0.845 | 0.926 | 0.515 | 0.584 |
| probability, τ 1, learned threshold | 0.25 | 2 / 2 / 12 / 150 | 0.513 | 0.532 | 0.535 | 0.535 | 0.531 | 0.584 | +0.001 | +0.016 | 0.951 | 0.951 | 0.438 | 0.409 | 0.716 | 0.845 | 0.926 | 0.515 | 0.584 |
| probability, τ 1, learned threshold | 0.5 | 2 / 2 / 12 / 150 | 0.513 | 0.532 | 0.535 | 0.535 | 0.531 | 0.584 | +0.001 | +0.016 | 0.951 | 0.951 | 0.438 | 0.409 | 0.716 | 0.845 | 0.926 | 0.515 | 0.584 |
| probability, τ 1, learned threshold | 0.75 | 2 / 2 / 12 / 150 | 0.513 | 0.532 | 0.535 | 0.535 | 0.531 | 0.584 | +0.001 | +0.016 | 0.951 | 0.951 | 0.438 | 0.409 | 0.716 | 0.845 | 0.926 | 0.515 | 0.584 |
| probability, τ 1, learned threshold | 1 | 2 / 2 / 12 / 150 | 0.513 | 0.532 | 0.535 | 0.535 | 0.531 | 0.584 | +0.001 | +0.016 | 0.951 | 0.951 | 0.438 | 0.409 | 0.716 | 0.845 | 0.926 | 0.515 | 0.584 |
| probability, τ 1, learned threshold | 1.25 | 2 / 2 / 12 / 150 | 0.513 | 0.532 | 0.535 | 0.535 | 0.531 | 0.584 | +0.001 | +0.016 | 0.951 | 0.951 | 0.438 | 0.408 | 0.716 | 0.845 | 0.926 | 0.515 | 0.584 |
| probability, τ 1, learned threshold | 1.5 | 2 / 2 / 12 / 150 | 0.513 | 0.532 | 0.535 | 0.535 | 0.531 | 0.585 | +0.001 | +0.016 | 0.951 | 0.951 | 0.438 | 0.408 | 0.716 | 0.845 | 0.926 | 0.515 | 0.585 |
| probability, τ 1, learned threshold | 2 | 2 / 2 / 12 / 150 | 0.513 | 0.532 | 0.535 | 0.535 | 0.531 | 0.585 | +0.001 | +0.017 | 0.951 | 0.951 | 0.438 | 0.408 | 0.716 | 0.845 | 0.926 | 0.515 | 0.585 |
| log-probability, τ 0.5, in-batch quantile | 0.1 | 8 / 1 / 8 / 150 | 0.531 | 0.533 | 0.538 | 0.535 | 0.538 | 0.552 | +0.005 | -0.016 | 0.949 | 0.950 | 0.438 | 0.422 | 0.711 | 0.840 | 0.926 | 0.548 | 0.552 |
| log-probability, τ 0.5, in-batch quantile | 0.25 | 36 / 1 / 7 / 150 | 0.529 | 0.534 | 0.535 | 0.534 | 0.541 | 0.545 | +0.002 | -0.023 | 0.948 | 0.950 | 0.436 | 0.425 | 0.718 | 0.842 | 0.925 | 0.541 | 0.545 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 36 / 1 / 40 / 150 | 0.526 | 0.532 | 0.528 | 0.532 | 0.540 | 0.544 | -0.006 | -0.024 | 0.948 | 0.951 | 0.437 | 0.432 | 0.716 | 0.842 | 0.924 | 0.539 | 0.544 |
| log-probability, τ 0.5, in-batch quantile | 0.75 | 108 / 1 / 87 / 150 | 0.526 | 0.533 | 0.545 | 0.532 | 0.545 | 0.544 | +0.012 | -0.024 | 0.953 | 0.951 | 0.437 | 0.437 | 0.717 | 0.837 | 0.923 | 0.538 | 0.544 |
| log-probability, τ 0.5, in-batch quantile | 1 | 36 / 1 / 47 / 150 | 0.525 | 0.533 | 0.535 | 0.533 | 0.539 | 0.536 | +0.002 | -0.032 | 0.950 | 0.949 | 0.431 | 0.439 | 0.713 | 0.838 | 0.927 | 0.529 | 0.536 |
| log-probability, τ 0.5, in-batch quantile | 1.25 | 49 / 1 / 49 / 150 | 0.521 | 0.531 | 0.536 | 0.536 | 0.536 | 0.529 | +0.003 | -0.039 | 0.949 | 0.949 | 0.431 | 0.435 | 0.708 | 0.841 | 0.924 | 0.522 | 0.529 |
| log-probability, τ 0.5, in-batch quantile | 1.5 | 109 / 1 / 109 / 150 | 0.527 | 0.536 | 0.532 | 0.532 | 0.532 | 0.531 | -0.001 | -0.037 | 0.946 | 0.947 | 0.440 | 0.438 | 0.719 | 0.843 | 0.924 | 0.522 | 0.531 |
| log-probability, τ 0.5, in-batch quantile | 2 | 108 / 1 / 119 / 150 | 0.526 | 0.536 | 0.533 | 0.533 | 0.532 | 0.534 | -0.000 | -0.034 | 0.948 | 0.949 | 0.440 | 0.439 | 0.719 | 0.841 | 0.925 | 0.524 | 0.534 |
| probability, τ 0.1, in-batch quantile | 0.1 | 2 / 1 / 8 / 150 | 0.578 | 0.536 | 0.539 | 0.535 | 0.546 | 0.556 | -0.002 | -0.012 | 0.950 | 0.952 | 0.439 | 0.422 | 0.714 | 0.845 | 0.924 | 0.581 | 0.556 |
| probability, τ 0.1, in-batch quantile | 0.25 | 2 / 1 / 8 / 150 | 0.578 | 0.538 | 0.538 | 0.535 | 0.545 | 0.556 | -0.003 | -0.012 | 0.949 | 0.951 | 0.439 | 0.423 | 0.712 | 0.845 | 0.924 | 0.581 | 0.556 |
| probability, τ 0.1, in-batch quantile | 0.5 | 23 / 1 / 23 / 150 | 0.577 | 0.534 | 0.556 | 0.537 | 0.556 | 0.551 | +0.015 | -0.017 | 0.956 | 0.949 | 0.437 | 0.424 | 0.715 | 0.843 | 0.925 | 0.581 | 0.551 |
| probability, τ 0.1, in-batch quantile | 0.75 | 2 / 1 / 2 / 150 | 0.577 | 0.537 | 0.539 | 0.538 | 0.539 | 0.554 | -0.002 | -0.014 | 0.949 | 0.952 | 0.438 | 0.424 | 0.712 | 0.846 | 0.924 | 0.581 | 0.554 |
| probability, τ 0.1, in-batch quantile | 1 | 34 / 1 / 36 / 150 | 0.577 | 0.535 | 0.544 | 0.539 | 0.544 | 0.551 | +0.003 | -0.017 | 0.950 | 0.951 | 0.439 | 0.422 | 0.714 | 0.842 | 0.925 | 0.581 | 0.551 |
| probability, τ 0.1, in-batch quantile | 1.25 | 21 / 1 / 21 / 150 | 0.576 | 0.538 | 0.552 | 0.537 | 0.552 | 0.551 | +0.011 | -0.017 | 0.952 | 0.950 | 0.433 | 0.427 | 0.715 | 0.839 | 0.926 | 0.580 | 0.551 |
| probability, τ 0.1, in-batch quantile | 1.5 | 13 / 1 / 21 / 150 | 0.575 | 0.534 | 0.550 | 0.537 | 0.550 | 0.548 | +0.009 | -0.020 | 0.955 | 0.949 | 0.435 | 0.432 | 0.713 | 0.841 | 0.927 | 0.580 | 0.548 |
| probability, τ 0.1, in-batch quantile | 2 | 26 / 1 / 13 / 150 | 0.574 | 0.533 | 0.550 | 0.535 | 0.550 | 0.552 | +0.009 | -0.016 | 0.952 | 0.952 | 0.430 | 0.434 | 0.716 | 0.839 | 0.925 | 0.580 | 0.552 |
| probability, τ 1, in-batch quantile | 0.1 | 2 / 1 / 8 / 150 | 0.513 | 0.537 | 0.538 | 0.535 | 0.545 | 0.556 | +0.004 | -0.012 | 0.949 | 0.951 | 0.439 | 0.423 | 0.715 | 0.846 | 0.924 | 0.515 | 0.556 |
| probability, τ 1, in-batch quantile | 0.25 | 2 / 1 / 8 / 150 | 0.513 | 0.536 | 0.538 | 0.535 | 0.544 | 0.556 | +0.004 | -0.012 | 0.950 | 0.951 | 0.439 | 0.422 | 0.714 | 0.846 | 0.924 | 0.515 | 0.556 |
| probability, τ 1, in-batch quantile | 0.5 | 2 / 1 / 8 / 150 | 0.513 | 0.536 | 0.539 | 0.535 | 0.545 | 0.556 | +0.004 | -0.012 | 0.949 | 0.952 | 0.439 | 0.422 | 0.714 | 0.846 | 0.924 | 0.515 | 0.556 |
| probability, τ 1, in-batch quantile | 0.75 | 2 / 1 / 8 / 150 | 0.513 | 0.536 | 0.539 | 0.536 | 0.545 | 0.556 | +0.005 | -0.013 | 0.950 | 0.952 | 0.439 | 0.422 | 0.713 | 0.846 | 0.924 | 0.515 | 0.556 |
| probability, τ 1, in-batch quantile | 1 | 2 / 1 / 8 / 150 | 0.513 | 0.536 | 0.539 | 0.535 | 0.545 | 0.555 | +0.004 | -0.013 | 0.950 | 0.951 | 0.439 | 0.423 | 0.713 | 0.845 | 0.924 | 0.515 | 0.555 |
| probability, τ 1, in-batch quantile | 1.25 | 2 / 1 / 8 / 150 | 0.513 | 0.536 | 0.538 | 0.535 | 0.545 | 0.556 | +0.004 | -0.012 | 0.950 | 0.952 | 0.439 | 0.423 | 0.713 | 0.845 | 0.924 | 0.515 | 0.556 |
| probability, τ 1, in-batch quantile | 1.5 | 2 / 1 / 4 / 150 | 0.513 | 0.537 | 0.538 | 0.536 | 0.533 | 0.553 | +0.004 | -0.015 | 0.949 | 0.951 | 0.439 | 0.423 | 0.713 | 0.845 | 0.924 | 0.515 | 0.553 |
| probability, τ 1, in-batch quantile | 2 | 2 / 1 / 8 / 150 | 0.513 | 0.538 | 0.539 | 0.535 | 0.543 | 0.554 | +0.005 | -0.014 | 0.949 | 0.951 | 0.439 | 0.424 | 0.712 | 0.845 | 0.924 | 0.514 | 0.554 |

## α = 0.05 (target coverage 0.95), 1-layer Transformer, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 17 / 500 | 0.534 | 0.523 | | | | 0.950 [0.944, 0.956] | | 0.597 | | | 0.948 [0.941, 0.954] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 1 | 0.535 | 0.520 | | | -0.003 | 0.950 [0.944, 0.955] | | 0.586 | | -0.011 | 0.954 [0.947, 0.959] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 2 | 0.530 | 0.520 | | | -0.003 | 0.949 [0.943, 0.954] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 0.1 | | 149 | 0.582 | 0.585 | | | +0.063 | 0.954 [0.947, 0.959] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 2 | 0.530 | 0.520 | | | -0.003 | 0.949 [0.943, 0.954] | | | | | |
| log-probability, τ 0.5, learned threshold | 1 | 6 | 0.517 | 0.515 | -0.005 [-0.008, -0.002] | -0.005 [-0.008, -0.002] | -0.008 | 0.948 [0.942, 0.954] | 0.5 | 0.567 | -0.019 [-0.022, -0.016] | -0.030 | 0.945 [0.938, 0.951] |
| probability, τ 0.1, learned threshold | 0.5 | 143 | 0.573 | 0.572 | -0.013 [-0.016, -0.010] | +0.053 [+0.047, +0.058] | +0.050 | 0.949 [0.942, 0.955] | 1 | 0.572 | -0.013 [-0.016, -0.010] | -0.025 | 0.947 [0.941, 0.953] |
| probability, τ 1, learned threshold | 0.1 | 2 | 0.527 | 0.521 | +0.001 [-0.000, +0.002] | +0.001 [-0.001, +0.003] | -0.002 | 0.951 [0.945, 0.956] | 0.1 | 0.571 | -0.015 [-0.017, -0.012] | -0.026 | 0.948 [0.942, 0.954] |
| log-probability, τ 0.5, in-batch quantile | 2 | 66 | 0.520 | 0.519 | -0.000 [-0.004, +0.004] | -0.001 [-0.005, +0.004] | -0.003 | 0.946 [0.939, 0.952] | 2 | 0.514 | -0.071 [-0.076, -0.066] | -0.083 | 0.947 [0.941, 0.953] |
| probability, τ 0.1, in-batch quantile | 0.1 | 7 | 0.520 | 0.520 | -0.065 [-0.071, -0.060] | +0.000 [-0.002, +0.003] | -0.003 | 0.949 [0.943, 0.954] | 1.5 | 0.547 | -0.039 [-0.042, -0.035] | -0.050 | 0.947 [0.941, 0.953] |
| probability, τ 1, in-batch quantile | 2 | 2 | 0.532 | 0.520 | +0.000 [-0.002, +0.002] | +0.000 [-0.002, +0.002] | -0.003 | 0.948 [0.942, 0.954] | 2 | 0.554 | -0.032 [-0.035, -0.029] | -0.043 | 0.950 [0.943, 0.955] |

### α = 0.05 (target coverage 0.95), 1-layer Transformer, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 2 / 1 / 2 / 150 | 0.534 | 0.530 | 0.520 | 0.520 | 0.520 | 0.586 | | | 0.949 | 0.954 | 0.439 | 0.416 | 0.724 | 0.845 | 0.928 | | 0.586 |
| control, selected by the validation soft size of probability, τ 0.1 | | 149 / 1 / 2 / 150 | 0.578 | 0.582 | 0.585 | 0.520 | 0.520 | 0.586 | | | 0.954 | 0.954 | 0.416 | 0.416 | 0.687 | 0.814 | 0.916 | | 0.586 |
| control, selected by the validation soft size of probability, τ 1 | | 2 / 1 / 2 / 150 | 0.514 | 0.530 | 0.520 | 0.520 | 0.520 | 0.586 | | | 0.949 | 0.954 | 0.439 | 0.416 | 0.724 | 0.845 | 0.928 | | 0.586 |
| log-probability, τ 0.5, learned threshold | 0.1 | 4 / 6 / 4 / 150 | 0.526 | 0.522 | 0.517 | 0.517 | 0.517 | 0.570 | -0.003 | -0.016 | 0.950 | 0.948 | 0.438 | 0.420 | 0.721 | 0.847 | 0.928 | 0.571 | 0.570 |
| log-probability, τ 0.5, learned threshold | 0.25 | 14 / 6 / 14 / 150 | 0.525 | 0.522 | 0.515 | 0.517 | 0.515 | 0.569 | -0.005 | -0.016 | 0.947 | 0.947 | 0.434 | 0.417 | 0.722 | 0.843 | 0.923 | 0.570 | 0.569 |
| log-probability, τ 0.5, learned threshold | 0.5 | 4 / 1 / 4 / 150 | 0.524 | 0.519 | 0.515 | 0.514 | 0.515 | 0.567 | -0.005 | -0.019 | 0.950 | 0.945 | 0.436 | 0.417 | 0.719 | 0.848 | 0.928 | 0.568 | 0.567 |
| log-probability, τ 0.5, learned threshold | 0.75 | 6 / 1 / 6 / 150 | 0.526 | 0.521 | 0.510 | 0.520 | 0.510 | 0.568 | -0.010 | -0.018 | 0.948 | 0.947 | 0.438 | 0.416 | 0.720 | 0.850 | 0.926 | 0.570 | 0.568 |
| log-probability, τ 0.5, learned threshold | 1 | 6 / 1 / 6 / 150 | 0.521 | 0.517 | 0.515 | 0.520 | 0.515 | 0.570 | -0.005 | -0.016 | 0.948 | 0.947 | 0.436 | 0.413 | 0.720 | 0.850 | 0.925 | 0.574 | 0.570 |
| log-probability, τ 0.5, learned threshold | 1.25 | 6 / 1 / 6 / 150 | 0.528 | 0.524 | 0.513 | 0.524 | 0.513 | 0.573 | -0.007 | -0.012 | 0.947 | 0.948 | 0.436 | 0.414 | 0.719 | 0.849 | 0.926 | 0.580 | 0.573 |
| log-probability, τ 0.5, learned threshold | 1.5 | 6 / 1 / 6 / 150 | 0.528 | 0.523 | 0.515 | 0.522 | 0.515 | 0.585 | -0.005 | -0.000 | 0.949 | 0.948 | 0.435 | 0.414 | 0.721 | 0.848 | 0.926 | 0.596 | 0.585 |
| log-probability, τ 0.5, learned threshold | 2 | 6 / 1 / 6 / 150 | 0.532 | 0.524 | 0.515 | 0.528 | 0.515 | 0.607 | -0.004 | +0.021 | 0.948 | 0.951 | 0.433 | 0.414 | 0.723 | 0.848 | 0.926 | 0.625 | 0.607 |
| probability, τ 0.1, learned threshold | 0.1 | 146 / 6 / 4 / 150 | 0.577 | 0.574 | 0.571 | 0.519 | 0.519 | 0.570 | -0.015 | -0.015 | 0.948 | 0.948 | 0.419 | 0.419 | 0.690 | 0.813 | 0.913 | 0.577 | 0.570 |
| probability, τ 0.1, learned threshold | 0.25 | 150 / 6 / 4 / 150 | 0.577 | 0.574 | 0.570 | 0.522 | 0.517 | 0.570 | -0.016 | -0.016 | 0.948 | 0.948 | 0.419 | 0.419 | 0.690 | 0.813 | 0.912 | 0.577 | 0.570 |
| probability, τ 0.1, learned threshold | 0.5 | 143 / 6 / 4 / 150 | 0.577 | 0.573 | 0.572 | 0.521 | 0.517 | 0.571 | -0.013 | -0.014 | 0.949 | 0.948 | 0.420 | 0.419 | 0.688 | 0.812 | 0.913 | 0.576 | 0.571 |
| probability, τ 0.1, learned threshold | 0.75 | 150 / 6 / 4 / 150 | 0.576 | 0.574 | 0.574 | 0.521 | 0.517 | 0.574 | -0.011 | -0.012 | 0.948 | 0.948 | 0.419 | 0.419 | 0.689 | 0.813 | 0.912 | 0.576 | 0.574 |
| probability, τ 0.1, learned threshold | 1 | 146 / 2 / 4 / 150 | 0.576 | 0.573 | 0.572 | 0.516 | 0.519 | 0.572 | -0.013 | -0.013 | 0.948 | 0.947 | 0.419 | 0.419 | 0.689 | 0.812 | 0.912 | 0.575 | 0.572 |
| probability, τ 0.1, learned threshold | 1.25 | 150 / 2 / 4 / 150 | 0.575 | 0.574 | 0.573 | 0.517 | 0.518 | 0.573 | -0.012 | -0.012 | 0.948 | 0.948 | 0.419 | 0.419 | 0.689 | 0.812 | 0.913 | 0.575 | 0.573 |
| probability, τ 0.1, learned threshold | 1.5 | 150 / 2 / 14 / 150 | 0.575 | 0.577 | 0.576 | 0.519 | 0.524 | 0.576 | -0.010 | -0.010 | 0.948 | 0.948 | 0.419 | 0.419 | 0.689 | 0.812 | 0.913 | 0.574 | 0.576 |
| probability, τ 0.1, learned threshold | 2 | 147 / 2 / 3 / 150 | 0.574 | 0.577 | 0.577 | 0.520 | 0.522 | 0.578 | -0.008 | -0.008 | 0.949 | 0.949 | 0.419 | 0.419 | 0.687 | 0.811 | 0.914 | 0.574 | 0.578 |
| probability, τ 1, learned threshold | 0.1 | 2 / 6 / 4 / 150 | 0.514 | 0.527 | 0.521 | 0.517 | 0.519 | 0.571 | +0.001 | -0.015 | 0.951 | 0.948 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.516 | 0.571 |
| probability, τ 1, learned threshold | 0.25 | 2 / 6 / 4 / 150 | 0.514 | 0.527 | 0.521 | 0.517 | 0.519 | 0.571 | +0.001 | -0.015 | 0.951 | 0.948 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.516 | 0.571 |
| probability, τ 1, learned threshold | 0.5 | 2 / 6 / 4 / 150 | 0.514 | 0.527 | 0.521 | 0.518 | 0.519 | 0.571 | +0.001 | -0.015 | 0.951 | 0.948 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.516 | 0.571 |
| probability, τ 1, learned threshold | 0.75 | 2 / 6 / 4 / 150 | 0.514 | 0.527 | 0.521 | 0.518 | 0.519 | 0.571 | +0.001 | -0.015 | 0.951 | 0.948 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.516 | 0.571 |
| probability, τ 1, learned threshold | 1 | 2 / 6 / 4 / 150 | 0.514 | 0.527 | 0.521 | 0.518 | 0.520 | 0.571 | +0.001 | -0.015 | 0.951 | 0.948 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.516 | 0.571 |
| probability, τ 1, learned threshold | 1.25 | 2 / 6 / 4 / 150 | 0.514 | 0.527 | 0.521 | 0.518 | 0.520 | 0.571 | +0.001 | -0.015 | 0.951 | 0.948 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.516 | 0.571 |
| probability, τ 1, learned threshold | 1.5 | 2 / 6 / 4 / 150 | 0.514 | 0.528 | 0.521 | 0.518 | 0.520 | 0.571 | +0.001 | -0.015 | 0.951 | 0.948 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.516 | 0.571 |
| probability, τ 1, learned threshold | 2 | 2 / 6 / 4 / 150 | 0.514 | 0.528 | 0.521 | 0.518 | 0.520 | 0.571 | +0.001 | -0.015 | 0.951 | 0.948 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.516 | 0.571 |
| log-probability, τ 0.5, in-batch quantile | 0.1 | 7 / 10 / 7 / 150 | 0.531 | 0.527 | 0.518 | 0.518 | 0.518 | 0.556 | -0.001 | -0.030 | 0.948 | 0.950 | 0.433 | 0.423 | 0.724 | 0.849 | 0.930 | 0.557 | 0.556 |
| log-probability, τ 0.5, in-batch quantile | 0.25 | 7 / 1 / 7 / 150 | 0.525 | 0.522 | 0.517 | 0.521 | 0.517 | 0.559 | -0.003 | -0.026 | 0.947 | 0.950 | 0.429 | 0.423 | 0.720 | 0.848 | 0.930 | 0.559 | 0.559 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 16 / 1 / 16 / 150 | 0.526 | 0.525 | 0.525 | 0.520 | 0.525 | 0.544 | +0.005 | -0.041 | 0.950 | 0.949 | 0.438 | 0.430 | 0.719 | 0.847 | 0.926 | 0.545 | 0.544 |
| log-probability, τ 0.5, in-batch quantile | 0.75 | 13 / 1 / 13 / 150 | 0.530 | 0.528 | 0.525 | 0.523 | 0.525 | 0.548 | +0.005 | -0.038 | 0.950 | 0.950 | 0.432 | 0.436 | 0.712 | 0.845 | 0.926 | 0.549 | 0.548 |
| log-probability, τ 0.5, in-batch quantile | 1 | 56 / 1 / 56 / 150 | 0.526 | 0.526 | 0.536 | 0.517 | 0.536 | 0.531 | +0.016 | -0.055 | 0.954 | 0.950 | 0.432 | 0.435 | 0.711 | 0.836 | 0.924 | 0.530 | 0.531 |
| log-probability, τ 0.5, in-batch quantile | 1.25 | 27 / 1 / 27 / 150 | 0.521 | 0.520 | 0.522 | 0.521 | 0.522 | 0.528 | +0.003 | -0.058 | 0.948 | 0.948 | 0.435 | 0.435 | 0.715 | 0.847 | 0.924 | 0.527 | 0.528 |
| log-probability, τ 0.5, in-batch quantile | 1.5 | 55 / 1 / 55 / 150 | 0.522 | 0.524 | 0.536 | 0.524 | 0.536 | 0.524 | +0.017 | -0.062 | 0.953 | 0.949 | 0.434 | 0.438 | 0.718 | 0.840 | 0.925 | 0.523 | 0.524 |
| log-probability, τ 0.5, in-batch quantile | 2 | 66 / 1 / 66 / 150 | 0.518 | 0.520 | 0.519 | 0.519 | 0.519 | 0.514 | -0.000 | -0.071 | 0.946 | 0.947 | 0.436 | 0.440 | 0.714 | 0.839 | 0.922 | 0.512 | 0.514 |
| probability, τ 0.1, in-batch quantile | 0.1 | 7 / 1 / 7 / 150 | 0.578 | 0.520 | 0.520 | 0.521 | 0.520 | 0.552 | -0.065 | -0.033 | 0.949 | 0.949 | 0.433 | 0.426 | 0.722 | 0.848 | 0.928 | 0.580 | 0.552 |
| probability, τ 0.1, in-batch quantile | 0.25 | 7 / 1 / 7 / 150 | 0.578 | 0.523 | 0.519 | 0.521 | 0.519 | 0.554 | -0.066 | -0.032 | 0.948 | 0.948 | 0.432 | 0.425 | 0.723 | 0.848 | 0.928 | 0.580 | 0.554 |
| probability, τ 0.1, in-batch quantile | 0.5 | 5 / 1 / 7 / 150 | 0.578 | 0.530 | 0.527 | 0.522 | 0.521 | 0.553 | -0.058 | -0.033 | 0.952 | 0.952 | 0.439 | 0.425 | 0.719 | 0.847 | 0.930 | 0.580 | 0.553 |
| probability, τ 0.1, in-batch quantile | 0.75 | 7 / 1 / 7 / 150 | 0.577 | 0.525 | 0.519 | 0.523 | 0.519 | 0.552 | -0.067 | -0.034 | 0.948 | 0.951 | 0.438 | 0.424 | 0.724 | 0.849 | 0.929 | 0.581 | 0.552 |
| probability, τ 0.1, in-batch quantile | 1 | 5 / 6 / 14 / 150 | 0.577 | 0.532 | 0.527 | 0.516 | 0.523 | 0.553 | -0.058 | -0.032 | 0.951 | 0.952 | 0.437 | 0.427 | 0.719 | 0.846 | 0.928 | 0.581 | 0.553 |
| probability, τ 0.1, in-batch quantile | 1.25 | 8 / 6 / 9 / 150 | 0.577 | 0.533 | 0.530 | 0.518 | 0.518 | 0.545 | -0.056 | -0.040 | 0.951 | 0.951 | 0.436 | 0.431 | 0.717 | 0.846 | 0.927 | 0.582 | 0.545 |
| probability, τ 0.1, in-batch quantile | 1.5 | 17 / 10 / 17 / 150 | 0.576 | 0.531 | 0.525 | 0.527 | 0.525 | 0.547 | -0.060 | -0.039 | 0.950 | 0.947 | 0.438 | 0.424 | 0.719 | 0.845 | 0.930 | 0.582 | 0.547 |
| probability, τ 0.1, in-batch quantile | 2 | 13 / 6 / 13 / 150 | 0.576 | 0.524 | 0.525 | 0.518 | 0.525 | 0.539 | -0.060 | -0.047 | 0.948 | 0.949 | 0.432 | 0.427 | 0.718 | 0.847 | 0.925 | 0.582 | 0.539 |
| probability, τ 1, in-batch quantile | 0.1 | 2 / 1 / 7 / 150 | 0.514 | 0.534 | 0.520 | 0.521 | 0.520 | 0.553 | +0.001 | -0.032 | 0.948 | 0.949 | 0.437 | 0.425 | 0.721 | 0.846 | 0.926 | 0.516 | 0.553 |
| probability, τ 1, in-batch quantile | 0.25 | 2 / 1 / 7 / 150 | 0.514 | 0.534 | 0.520 | 0.521 | 0.521 | 0.553 | +0.001 | -0.032 | 0.948 | 0.949 | 0.437 | 0.425 | 0.721 | 0.846 | 0.926 | 0.516 | 0.553 |
| probability, τ 1, in-batch quantile | 0.5 | 2 / 1 / 7 / 150 | 0.514 | 0.533 | 0.520 | 0.521 | 0.521 | 0.552 | +0.000 | -0.033 | 0.948 | 0.949 | 0.436 | 0.425 | 0.722 | 0.846 | 0.926 | 0.516 | 0.552 |
| probability, τ 1, in-batch quantile | 0.75 | 2 / 1 / 7 / 150 | 0.514 | 0.533 | 0.519 | 0.521 | 0.520 | 0.553 | -0.000 | -0.033 | 0.948 | 0.949 | 0.437 | 0.425 | 0.721 | 0.845 | 0.927 | 0.516 | 0.553 |
| probability, τ 1, in-batch quantile | 1 | 2 / 1 / 7 / 150 | 0.514 | 0.533 | 0.520 | 0.521 | 0.520 | 0.553 | -0.000 | -0.033 | 0.948 | 0.949 | 0.437 | 0.426 | 0.721 | 0.845 | 0.927 | 0.516 | 0.553 |
| probability, τ 1, in-batch quantile | 1.25 | 2 / 1 / 7 / 150 | 0.514 | 0.532 | 0.520 | 0.520 | 0.520 | 0.554 | +0.000 | -0.032 | 0.948 | 0.950 | 0.436 | 0.426 | 0.721 | 0.846 | 0.927 | 0.516 | 0.554 |
| probability, τ 1, in-batch quantile | 1.5 | 2 / 1 / 7 / 150 | 0.514 | 0.532 | 0.519 | 0.521 | 0.519 | 0.552 | -0.000 | -0.034 | 0.948 | 0.949 | 0.437 | 0.425 | 0.721 | 0.846 | 0.927 | 0.516 | 0.552 |
| probability, τ 1, in-batch quantile | 2 | 2 / 1 / 7 / 150 | 0.513 | 0.532 | 0.520 | 0.522 | 0.517 | 0.554 | +0.000 | -0.032 | 0.948 | 0.950 | 0.436 | 0.425 | 0.720 | 0.846 | 0.927 | 0.516 | 0.554 |

## α = 0.1 (target coverage 0.9), per-step MLP, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 14 / 500 | 0.400 | 0.394 | | | | 0.900 [0.892, 0.909] | | 0.482 | | | 0.905 [0.897, 0.914] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 1 | 0.396 | 0.390 | | | -0.004 | 0.900 [0.891, 0.909] | | 0.423 | | -0.060 | 0.899 [0.890, 0.907] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 10 | 0.393 | 0.393 | | | -0.001 | 0.901 [0.892, 0.910] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 0.1 | | 17 | 0.394 | 0.391 | | | -0.003 | 0.900 [0.891, 0.909] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 1 | 0.396 | 0.390 | | | -0.004 | 0.900 [0.891, 0.909] | | | | | |
| log-probability, τ 0.5, learned threshold | 2 | 23 | 0.383 | 0.391 | -0.002 [-0.005, +0.001] | +0.000 [-0.003, +0.003] | -0.003 | 0.902 [0.894, 0.910] | 2 | 0.420 | -0.003 [-0.005, +0.000] | -0.062 | 0.902 [0.893, 0.910] |
| probability, τ 0.1, learned threshold | 0.75 | 4 | 0.391 | 0.395 | +0.004 [+0.001, +0.006] | +0.005 [+0.003, +0.006] | +0.001 | 0.902 [0.893, 0.911] | 0.75 | 0.432 | +0.010 [+0.008, +0.012] | -0.050 | 0.901 [0.892, 0.910] |
| probability, τ 1, learned threshold | 2 | 2 | 0.392 | 0.390 | +0.000 [-0.001, +0.001] | +0.000 [-0.001, +0.001] | -0.004 | 0.901 [0.893, 0.910] | 0.75 | 0.428 | +0.005 [+0.003, +0.007] | -0.054 | 0.899 [0.891, 0.908] |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 36 | 0.387 | 0.395 | +0.002 [-0.000, +0.005] | +0.005 [+0.002, +0.007] | +0.001 | 0.901 [0.893, 0.910] | 1.5 | 0.390 | -0.033 [-0.037, -0.028] | -0.092 | 0.900 [0.892, 0.908] |
| probability, τ 0.1, in-batch quantile | 0.5 | 19 | 0.393 | 0.392 | +0.001 [-0.001, +0.003] | +0.002 [-0.000, +0.004] | -0.002 | 0.898 [0.889, 0.907] | 0.75 | 0.399 | -0.023 [-0.027, -0.020] | -0.083 | 0.898 [0.890, 0.906] |
| probability, τ 1, in-batch quantile | 2 | 10 | 0.394 | 0.391 | +0.000 [-0.002, +0.002] | +0.000 [-0.002, +0.002] | -0.003 | 0.897 [0.888, 0.906] | 2 | 0.408 | -0.015 [-0.018, -0.012] | -0.075 | 0.902 [0.894, 0.911] |

### α = 0.1 (target coverage 0.9), per-step MLP, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 10 / 1 / 7 / 150 | 0.402 | 0.393 | 0.393 | 0.390 | 0.389 | 0.423 | | | 0.901 | 0.899 | 0.439 | 0.410 | 0.716 | 0.844 | 0.927 | | 0.423 |
| control, selected by the validation soft size of probability, τ 0.1 | | 17 / 1 / 7 / 150 | 0.549 | 0.394 | 0.391 | 0.390 | 0.389 | 0.423 | | | 0.900 | 0.899 | 0.435 | 0.410 | 0.718 | 0.842 | 0.929 | | 0.423 |
| control, selected by the validation soft size of probability, τ 1 | | 1 / 1 / 7 / 150 | 0.510 | 0.396 | 0.390 | 0.390 | 0.389 | 0.423 | | | 0.900 | 0.899 | 0.441 | 0.410 | 0.714 | 0.848 | 0.928 | | 0.423 |
| log-probability, τ 0.5, learned threshold | 0.1 | 13 / 2 / 2 / 150 | 0.403 | 0.393 | 0.391 | 0.390 | 0.390 | 0.429 | -0.002 | +0.006 | 0.900 | 0.900 | 0.440 | 0.408 | 0.721 | 0.844 | 0.928 | 0.434 | 0.429 |
| log-probability, τ 0.5, learned threshold | 0.25 | 13 / 2 / 2 / 150 | 0.401 | 0.391 | 0.391 | 0.389 | 0.389 | 0.431 | -0.002 | +0.008 | 0.900 | 0.901 | 0.441 | 0.409 | 0.721 | 0.844 | 0.928 | 0.436 | 0.431 |
| log-probability, τ 0.5, learned threshold | 0.5 | 16 / 1 / 2 / 150 | 0.400 | 0.391 | 0.390 | 0.394 | 0.387 | 0.432 | -0.003 | +0.010 | 0.900 | 0.903 | 0.440 | 0.408 | 0.720 | 0.843 | 0.927 | 0.437 | 0.432 |
| log-probability, τ 0.5, learned threshold | 0.75 | 16 / 1 / 16 / 150 | 0.397 | 0.389 | 0.392 | 0.392 | 0.392 | 0.429 | -0.001 | +0.007 | 0.902 | 0.903 | 0.441 | 0.409 | 0.718 | 0.843 | 0.927 | 0.434 | 0.429 |
| log-probability, τ 0.5, learned threshold | 1 | 23 / 1 / 21 / 150 | 0.396 | 0.388 | 0.395 | 0.392 | 0.392 | 0.427 | +0.002 | +0.004 | 0.902 | 0.901 | 0.438 | 0.410 | 0.717 | 0.843 | 0.927 | 0.432 | 0.427 |
| log-probability, τ 0.5, learned threshold | 1.25 | 23 / 1 / 23 / 150 | 0.394 | 0.386 | 0.394 | 0.392 | 0.394 | 0.424 | +0.001 | +0.001 | 0.903 | 0.902 | 0.439 | 0.411 | 0.718 | 0.842 | 0.927 | 0.429 | 0.424 |
| log-probability, τ 0.5, learned threshold | 1.5 | 23 / 1 / 23 / 150 | 0.393 | 0.385 | 0.395 | 0.392 | 0.395 | 0.423 | +0.002 | +0.001 | 0.903 | 0.902 | 0.437 | 0.412 | 0.718 | 0.842 | 0.928 | 0.428 | 0.423 |
| log-probability, τ 0.5, learned threshold | 2 | 23 / 1 / 23 / 150 | 0.390 | 0.383 | 0.391 | 0.395 | 0.391 | 0.420 | -0.002 | -0.003 | 0.902 | 0.902 | 0.438 | 0.414 | 0.719 | 0.844 | 0.928 | 0.424 | 0.420 |
| probability, τ 0.1, learned threshold | 0.1 | 2 / 2 / 2 / 150 | 0.549 | 0.392 | 0.390 | 0.390 | 0.390 | 0.428 | -0.001 | +0.005 | 0.901 | 0.899 | 0.438 | 0.408 | 0.715 | 0.845 | 0.926 | 0.566 | 0.428 |
| probability, τ 0.1, learned threshold | 0.25 | 2 / 2 / 2 / 150 | 0.549 | 0.392 | 0.390 | 0.390 | 0.390 | 0.429 | -0.001 | +0.006 | 0.901 | 0.900 | 0.438 | 0.409 | 0.716 | 0.845 | 0.926 | 0.566 | 0.429 |
| probability, τ 0.1, learned threshold | 0.5 | 4 / 2 / 4 / 150 | 0.550 | 0.392 | 0.394 | 0.390 | 0.394 | 0.432 | +0.003 | +0.010 | 0.901 | 0.901 | 0.436 | 0.409 | 0.717 | 0.841 | 0.927 | 0.566 | 0.432 |
| probability, τ 0.1, learned threshold | 0.75 | 4 / 2 / 4 / 150 | 0.550 | 0.391 | 0.395 | 0.391 | 0.395 | 0.432 | +0.004 | +0.010 | 0.902 | 0.901 | 0.436 | 0.409 | 0.717 | 0.841 | 0.928 | 0.567 | 0.432 |
| probability, τ 0.1, learned threshold | 1 | 2 / 2 / 4 / 150 | 0.550 | 0.392 | 0.393 | 0.393 | 0.394 | 0.433 | +0.002 | +0.010 | 0.903 | 0.901 | 0.438 | 0.409 | 0.715 | 0.846 | 0.927 | 0.567 | 0.433 |
| probability, τ 0.1, learned threshold | 1.25 | 2 / 2 / 2 / 150 | 0.551 | 0.392 | 0.393 | 0.393 | 0.393 | 0.434 | +0.002 | +0.012 | 0.903 | 0.902 | 0.438 | 0.410 | 0.715 | 0.846 | 0.927 | 0.567 | 0.434 |
| probability, τ 0.1, learned threshold | 1.5 | 2 / 2 / 4 / 150 | 0.552 | 0.393 | 0.393 | 0.393 | 0.394 | 0.437 | +0.002 | +0.014 | 0.903 | 0.902 | 0.438 | 0.410 | 0.716 | 0.846 | 0.927 | 0.567 | 0.437 |
| probability, τ 0.1, learned threshold | 2 | 4 / 2 / 4 / 150 | 0.552 | 0.392 | 0.396 | 0.393 | 0.396 | 0.437 | +0.005 | +0.015 | 0.902 | 0.902 | 0.437 | 0.410 | 0.717 | 0.841 | 0.929 | 0.567 | 0.437 |
| probability, τ 1, learned threshold | 0.1 | 2 / 2 / 4 / 150 | 0.510 | 0.392 | 0.390 | 0.390 | 0.395 | 0.428 | -0.000 | +0.005 | 0.901 | 0.899 | 0.438 | 0.409 | 0.716 | 0.845 | 0.926 | 0.514 | 0.428 |
| probability, τ 1, learned threshold | 0.25 | 2 / 2 / 4 / 150 | 0.510 | 0.392 | 0.390 | 0.390 | 0.395 | 0.428 | -0.000 | +0.005 | 0.901 | 0.899 | 0.438 | 0.409 | 0.716 | 0.845 | 0.926 | 0.514 | 0.428 |
| probability, τ 1, learned threshold | 0.5 | 2 / 2 / 4 / 150 | 0.510 | 0.392 | 0.390 | 0.390 | 0.395 | 0.428 | -0.000 | +0.005 | 0.901 | 0.899 | 0.438 | 0.409 | 0.716 | 0.845 | 0.926 | 0.514 | 0.428 |
| probability, τ 1, learned threshold | 0.75 | 2 / 2 / 4 / 150 | 0.510 | 0.392 | 0.390 | 0.390 | 0.395 | 0.428 | -0.000 | +0.005 | 0.901 | 0.899 | 0.438 | 0.409 | 0.716 | 0.845 | 0.926 | 0.514 | 0.428 |
| probability, τ 1, learned threshold | 1 | 2 / 2 / 4 / 150 | 0.510 | 0.392 | 0.390 | 0.390 | 0.395 | 0.428 | -0.000 | +0.005 | 0.901 | 0.899 | 0.438 | 0.409 | 0.716 | 0.845 | 0.926 | 0.514 | 0.428 |
| probability, τ 1, learned threshold | 1.25 | 2 / 2 / 4 / 150 | 0.510 | 0.392 | 0.390 | 0.390 | 0.395 | 0.428 | -0.000 | +0.005 | 0.901 | 0.899 | 0.438 | 0.408 | 0.716 | 0.845 | 0.926 | 0.514 | 0.428 |
| probability, τ 1, learned threshold | 1.5 | 2 / 2 / 4 / 150 | 0.510 | 0.392 | 0.390 | 0.390 | 0.395 | 0.428 | +0.000 | +0.005 | 0.901 | 0.899 | 0.438 | 0.408 | 0.716 | 0.845 | 0.926 | 0.514 | 0.428 |
| probability, τ 1, learned threshold | 2 | 2 / 2 / 4 / 150 | 0.510 | 0.392 | 0.390 | 0.390 | 0.395 | 0.428 | +0.000 | +0.005 | 0.901 | 0.899 | 0.438 | 0.408 | 0.716 | 0.845 | 0.926 | 0.514 | 0.428 |
| log-probability, τ 0.5, in-batch quantile | 0.1 | 21 / 1 / 21 / 150 | 0.402 | 0.392 | 0.397 | 0.390 | 0.397 | 0.406 | +0.004 | -0.017 | 0.899 | 0.900 | 0.436 | 0.420 | 0.715 | 0.841 | 0.927 | 0.410 | 0.406 |
| log-probability, τ 0.5, in-batch quantile | 0.25 | 32 / 1 / 31 / 150 | 0.400 | 0.393 | 0.396 | 0.388 | 0.394 | 0.402 | +0.003 | -0.021 | 0.902 | 0.900 | 0.435 | 0.426 | 0.720 | 0.844 | 0.925 | 0.404 | 0.402 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 36 / 1 / 36 / 150 | 0.393 | 0.387 | 0.395 | 0.391 | 0.395 | 0.391 | +0.002 | -0.031 | 0.901 | 0.895 | 0.434 | 0.433 | 0.718 | 0.841 | 0.927 | 0.395 | 0.391 |
| log-probability, τ 0.5, in-batch quantile | 0.75 | 48 / 1 / 48 / 150 | 0.397 | 0.393 | 0.392 | 0.389 | 0.392 | 0.388 | -0.001 | -0.035 | 0.895 | 0.896 | 0.431 | 0.439 | 0.711 | 0.839 | 0.924 | 0.391 | 0.388 |
| log-probability, τ 0.5, in-batch quantile | 1 | 90 / 1 / 90 / 150 | 0.394 | 0.390 | 0.393 | 0.390 | 0.393 | 0.390 | +0.001 | -0.033 | 0.897 | 0.896 | 0.435 | 0.435 | 0.717 | 0.842 | 0.923 | 0.392 | 0.390 |
| log-probability, τ 0.5, in-batch quantile | 1.25 | 111 / 1 / 111 / 150 | 0.395 | 0.393 | 0.387 | 0.392 | 0.387 | 0.384 | -0.005 | -0.039 | 0.897 | 0.897 | 0.438 | 0.439 | 0.716 | 0.842 | 0.926 | 0.385 | 0.384 |
| log-probability, τ 0.5, in-batch quantile | 1.5 | 150 / 1 / 135 / 150 | 0.393 | 0.391 | 0.390 | 0.393 | 0.390 | 0.390 | -0.003 | -0.033 | 0.900 | 0.900 | 0.435 | 0.435 | 0.717 | 0.840 | 0.925 | 0.391 | 0.390 |
| log-probability, τ 0.5, in-batch quantile | 2 | 83 / 1 / 1 / 150 | 0.394 | 0.395 | 0.395 | 0.395 | 0.395 | 0.393 | +0.003 | -0.030 | 0.901 | 0.899 | 0.437 | 0.440 | 0.714 | 0.843 | 0.924 | 0.393 | 0.393 |
| probability, τ 0.1, in-batch quantile | 0.1 | 10 / 1 / 18 / 150 | 0.548 | 0.396 | 0.388 | 0.389 | 0.397 | 0.407 | -0.004 | -0.016 | 0.896 | 0.901 | 0.438 | 0.422 | 0.715 | 0.843 | 0.927 | 0.558 | 0.407 |
| probability, τ 0.1, in-batch quantile | 0.25 | 10 / 1 / 21 / 150 | 0.547 | 0.394 | 0.391 | 0.390 | 0.397 | 0.403 | -0.000 | -0.019 | 0.897 | 0.899 | 0.437 | 0.422 | 0.715 | 0.842 | 0.927 | 0.557 | 0.403 |
| probability, τ 0.1, in-batch quantile | 0.5 | 19 / 1 / 19 / 150 | 0.547 | 0.393 | 0.392 | 0.388 | 0.392 | 0.402 | +0.001 | -0.020 | 0.898 | 0.898 | 0.438 | 0.426 | 0.721 | 0.843 | 0.923 | 0.556 | 0.402 |
| probability, τ 0.1, in-batch quantile | 0.75 | 14 / 1 / 20 / 150 | 0.546 | 0.400 | 0.397 | 0.388 | 0.402 | 0.399 | +0.006 | -0.023 | 0.900 | 0.898 | 0.432 | 0.431 | 0.712 | 0.838 | 0.924 | 0.553 | 0.399 |
| probability, τ 0.1, in-batch quantile | 1 | 26 / 1 / 71 / 150 | 0.544 | 0.396 | 0.397 | 0.389 | 0.391 | 0.395 | +0.006 | -0.027 | 0.900 | 0.898 | 0.431 | 0.435 | 0.714 | 0.844 | 0.926 | 0.550 | 0.395 |
| probability, τ 0.1, in-batch quantile | 1.25 | 14 / 1 / 45 / 150 | 0.544 | 0.400 | 0.402 | 0.390 | 0.397 | 0.393 | +0.011 | -0.029 | 0.902 | 0.897 | 0.438 | 0.436 | 0.713 | 0.841 | 0.926 | 0.548 | 0.393 |
| probability, τ 0.1, in-batch quantile | 1.5 | 63 / 1 / 1 / 150 | 0.543 | 0.397 | 0.407 | 0.393 | 0.393 | 0.394 | +0.016 | -0.028 | 0.901 | 0.898 | 0.434 | 0.437 | 0.710 | 0.837 | 0.921 | 0.545 | 0.394 |
| probability, τ 0.1, in-batch quantile | 2 | 53 / 1 / 1 / 150 | 0.539 | 0.397 | 0.395 | 0.390 | 0.390 | 0.391 | +0.004 | -0.032 | 0.896 | 0.900 | 0.429 | 0.435 | 0.713 | 0.835 | 0.923 | 0.540 | 0.391 |
| probability, τ 1, in-batch quantile | 0.1 | 10 / 1 / 3 / 150 | 0.510 | 0.396 | 0.386 | 0.390 | 0.403 | 0.406 | -0.004 | -0.016 | 0.895 | 0.900 | 0.438 | 0.423 | 0.715 | 0.843 | 0.927 | 0.512 | 0.406 |
| probability, τ 1, in-batch quantile | 0.25 | 10 / 1 / 18 / 150 | 0.510 | 0.396 | 0.387 | 0.390 | 0.399 | 0.406 | -0.003 | -0.017 | 0.896 | 0.900 | 0.439 | 0.423 | 0.715 | 0.843 | 0.928 | 0.512 | 0.406 |
| probability, τ 1, in-batch quantile | 0.5 | 10 / 1 / 18 / 150 | 0.510 | 0.396 | 0.389 | 0.389 | 0.398 | 0.407 | -0.001 | -0.015 | 0.896 | 0.900 | 0.439 | 0.421 | 0.714 | 0.843 | 0.927 | 0.512 | 0.407 |
| probability, τ 1, in-batch quantile | 0.75 | 10 / 1 / 18 / 150 | 0.509 | 0.394 | 0.388 | 0.389 | 0.399 | 0.408 | -0.002 | -0.015 | 0.897 | 0.900 | 0.438 | 0.421 | 0.713 | 0.843 | 0.928 | 0.512 | 0.408 |
| probability, τ 1, in-batch quantile | 1 | 10 / 1 / 21 / 150 | 0.510 | 0.397 | 0.389 | 0.389 | 0.396 | 0.407 | -0.001 | -0.015 | 0.896 | 0.901 | 0.438 | 0.421 | 0.714 | 0.841 | 0.928 | 0.512 | 0.407 |
| probability, τ 1, in-batch quantile | 1.25 | 10 / 1 / 8 / 150 | 0.509 | 0.396 | 0.387 | 0.389 | 0.398 | 0.406 | -0.003 | -0.016 | 0.896 | 0.900 | 0.437 | 0.422 | 0.713 | 0.842 | 0.926 | 0.512 | 0.406 |
| probability, τ 1, in-batch quantile | 1.5 | 10 / 1 / 21 / 150 | 0.509 | 0.396 | 0.388 | 0.389 | 0.398 | 0.406 | -0.002 | -0.016 | 0.896 | 0.901 | 0.436 | 0.420 | 0.715 | 0.843 | 0.927 | 0.512 | 0.406 |
| probability, τ 1, in-batch quantile | 2 | 10 / 1 / 21 / 150 | 0.509 | 0.394 | 0.391 | 0.390 | 0.395 | 0.408 | +0.000 | -0.015 | 0.897 | 0.902 | 0.437 | 0.422 | 0.716 | 0.842 | 0.929 | 0.512 | 0.408 |

## α = 0.1 (target coverage 0.9), 1-layer Transformer, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 17 / 500 | 0.400 | 0.381 | | | | 0.898 [0.889, 0.907] | | 0.451 | | | 0.896 [0.887, 0.905] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 1 | 0.396 | 0.380 | | | -0.001 | 0.899 [0.891, 0.908] | | 0.426 | | -0.025 | 0.898 [0.889, 0.906] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 18 | 0.393 | 0.383 | | | +0.001 | 0.898 [0.889, 0.906] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 0.1 | | 1 | 0.396 | 0.380 | | | -0.001 | 0.899 [0.891, 0.908] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 1 | 0.396 | 0.380 | | | -0.001 | 0.899 [0.891, 0.908] | | | | | |
| log-probability, τ 0.5, learned threshold | 1.5 | 14 | 0.387 | 0.374 | -0.009 [-0.012, -0.006] | -0.006 [-0.009, -0.003] | -0.007 | 0.895 [0.887, 0.903] | 0.75 | 0.429 | +0.002 [-0.000, +0.005] | -0.022 | 0.898 [0.889, 0.907] |
| probability, τ 0.1, learned threshold | 0.1 | 2 | 0.392 | 0.377 | -0.004 [-0.005, -0.002] | -0.004 [-0.005, -0.002] | -0.005 | 0.901 [0.893, 0.909] | 0.1 | 0.421 | -0.005 [-0.007, -0.002] | -0.029 | 0.896 [0.887, 0.904] |
| probability, τ 1, learned threshold | 0.1 | 2 | 0.392 | 0.377 | -0.004 [-0.005, -0.002] | -0.004 [-0.005, -0.002] | -0.005 | 0.901 [0.893, 0.909] | 0.1 | 0.421 | -0.005 [-0.007, -0.002] | -0.029 | 0.896 [0.887, 0.905] |
| log-probability, τ 0.5, in-batch quantile | 0.25 | 14 | 0.382 | 0.378 | -0.005 [-0.008, -0.002] | -0.002 [-0.005, +0.001] | -0.003 | 0.896 [0.888, 0.905] | 1.5 | 0.377 | -0.049 [-0.053, -0.045] | -0.074 | 0.897 [0.889, 0.906] |
| probability, τ 0.1, in-batch quantile | 0.1 | 11 | 0.387 | 0.380 | -0.000 [-0.003, +0.002] | -0.000 [-0.003, +0.002] | -0.001 | 0.899 [0.891, 0.908] | 2 | 0.387 | -0.039 [-0.043, -0.035] | -0.064 | 0.895 [0.886, 0.903] |
| probability, τ 1, in-batch quantile | 0.1 | 1 | 0.390 | 0.376 | -0.004 [-0.005, -0.003] | -0.004 [-0.005, -0.003] | -0.005 | 0.897 [0.888, 0.905] | 0.25 | 0.408 | -0.018 [-0.021, -0.016] | -0.043 | 0.894 [0.885, 0.903] |

### α = 0.1 (target coverage 0.9), 1-layer Transformer, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 18 / 1 / 6 / 150 | 0.404 | 0.393 | 0.383 | 0.380 | 0.381 | 0.426 | | | 0.898 | 0.898 | 0.437 | 0.416 | 0.717 | 0.841 | 0.927 | | 0.426 |
| control, selected by the validation soft size of probability, τ 0.1 | | 1 / 1 / 6 / 150 | 0.555 | 0.396 | 0.380 | 0.380 | 0.381 | 0.426 | | | 0.899 | 0.898 | 0.437 | 0.416 | 0.724 | 0.847 | 0.928 | | 0.426 |
| control, selected by the validation soft size of probability, τ 1 | | 1 / 1 / 6 / 150 | 0.511 | 0.396 | 0.380 | 0.380 | 0.381 | 0.426 | | | 0.899 | 0.898 | 0.437 | 0.416 | 0.724 | 0.847 | 0.928 | | 0.426 |
| log-probability, τ 0.5, learned threshold | 0.1 | 20 / 6 / 20 / 150 | 0.401 | 0.390 | 0.384 | 0.375 | 0.384 | 0.421 | +0.001 | -0.006 | 0.895 | 0.896 | 0.438 | 0.418 | 0.716 | 0.842 | 0.925 | 0.424 | 0.421 |
| log-probability, τ 0.5, learned threshold | 0.25 | 20 / 6 / 20 / 150 | 0.401 | 0.390 | 0.381 | 0.375 | 0.381 | 0.422 | -0.002 | -0.004 | 0.894 | 0.896 | 0.436 | 0.417 | 0.717 | 0.842 | 0.924 | 0.426 | 0.422 |
| log-probability, τ 0.5, learned threshold | 0.5 | 12 / 1 / 4 / 150 | 0.401 | 0.392 | 0.375 | 0.381 | 0.382 | 0.424 | -0.007 | -0.002 | 0.899 | 0.897 | 0.434 | 0.419 | 0.721 | 0.845 | 0.926 | 0.427 | 0.424 |
| log-probability, τ 0.5, learned threshold | 0.75 | 4 / 1 / 4 / 150 | 0.400 | 0.388 | 0.380 | 0.380 | 0.380 | 0.429 | -0.003 | +0.002 | 0.898 | 0.898 | 0.436 | 0.419 | 0.721 | 0.849 | 0.929 | 0.432 | 0.429 |
| log-probability, τ 0.5, learned threshold | 1 | 20 / 1 / 4 / 150 | 0.399 | 0.390 | 0.379 | 0.381 | 0.378 | 0.432 | -0.004 | +0.006 | 0.895 | 0.899 | 0.433 | 0.418 | 0.718 | 0.843 | 0.923 | 0.437 | 0.432 |
| log-probability, τ 0.5, learned threshold | 1.25 | 6 / 1 / 4 / 150 | 0.397 | 0.387 | 0.373 | 0.380 | 0.379 | 0.431 | -0.009 | +0.005 | 0.897 | 0.898 | 0.438 | 0.418 | 0.721 | 0.849 | 0.926 | 0.437 | 0.431 |
| log-probability, τ 0.5, learned threshold | 1.5 | 14 / 1 / 6 / 150 | 0.396 | 0.387 | 0.374 | 0.382 | 0.375 | 0.434 | -0.009 | +0.008 | 0.895 | 0.899 | 0.436 | 0.416 | 0.723 | 0.844 | 0.925 | 0.441 | 0.434 |
| log-probability, τ 0.5, learned threshold | 2 | 6 / 1 / 3 / 150 | 0.398 | 0.390 | 0.375 | 0.383 | 0.383 | 0.446 | -0.007 | +0.020 | 0.898 | 0.900 | 0.434 | 0.417 | 0.720 | 0.847 | 0.927 | 0.454 | 0.446 |
| probability, τ 0.1, learned threshold | 0.1 | 2 / 6 / 20 / 150 | 0.554 | 0.392 | 0.377 | 0.375 | 0.385 | 0.421 | -0.004 | -0.005 | 0.901 | 0.896 | 0.442 | 0.419 | 0.725 | 0.847 | 0.930 | 0.570 | 0.421 |
| probability, τ 0.1, learned threshold | 0.25 | 2 / 6 / 4 / 150 | 0.554 | 0.392 | 0.376 | 0.376 | 0.382 | 0.421 | -0.004 | -0.005 | 0.900 | 0.896 | 0.442 | 0.419 | 0.725 | 0.847 | 0.929 | 0.570 | 0.421 |
| probability, τ 0.1, learned threshold | 0.5 | 2 / 6 / 4 / 150 | 0.555 | 0.393 | 0.376 | 0.377 | 0.382 | 0.423 | -0.004 | -0.003 | 0.900 | 0.896 | 0.443 | 0.419 | 0.725 | 0.847 | 0.930 | 0.570 | 0.423 |
| probability, τ 0.1, learned threshold | 0.75 | 2 / 6 / 2 / 150 | 0.555 | 0.393 | 0.377 | 0.377 | 0.377 | 0.424 | -0.004 | -0.002 | 0.900 | 0.896 | 0.443 | 0.419 | 0.725 | 0.847 | 0.929 | 0.569 | 0.424 |
| probability, τ 0.1, learned threshold | 1 | 2 / 2 / 12 / 150 | 0.556 | 0.394 | 0.377 | 0.377 | 0.377 | 0.423 | -0.003 | -0.003 | 0.900 | 0.896 | 0.443 | 0.419 | 0.725 | 0.847 | 0.929 | 0.569 | 0.423 |
| probability, τ 0.1, learned threshold | 1.25 | 2 / 2 / 12 / 150 | 0.557 | 0.395 | 0.376 | 0.376 | 0.377 | 0.426 | -0.004 | -0.000 | 0.900 | 0.897 | 0.443 | 0.419 | 0.725 | 0.847 | 0.929 | 0.569 | 0.426 |
| probability, τ 0.1, learned threshold | 1.5 | 2 / 2 / 12 / 150 | 0.557 | 0.394 | 0.377 | 0.377 | 0.377 | 0.426 | -0.003 | -0.000 | 0.900 | 0.895 | 0.443 | 0.420 | 0.726 | 0.847 | 0.929 | 0.569 | 0.426 |
| probability, τ 0.1, learned threshold | 2 | 2 / 2 / 12 / 150 | 0.557 | 0.392 | 0.377 | 0.377 | 0.377 | 0.426 | -0.003 | -0.000 | 0.900 | 0.895 | 0.443 | 0.419 | 0.726 | 0.847 | 0.929 | 0.568 | 0.426 |
| probability, τ 1, learned threshold | 0.1 | 2 / 6 / 20 / 150 | 0.511 | 0.392 | 0.377 | 0.374 | 0.384 | 0.421 | -0.004 | -0.005 | 0.901 | 0.896 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.515 | 0.421 |
| probability, τ 1, learned threshold | 0.25 | 2 / 6 / 20 / 150 | 0.511 | 0.392 | 0.377 | 0.374 | 0.384 | 0.421 | -0.004 | -0.005 | 0.901 | 0.896 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.515 | 0.421 |
| probability, τ 1, learned threshold | 0.5 | 2 / 6 / 20 / 150 | 0.511 | 0.392 | 0.377 | 0.374 | 0.384 | 0.421 | -0.004 | -0.005 | 0.901 | 0.896 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.515 | 0.421 |
| probability, τ 1, learned threshold | 0.75 | 2 / 6 / 20 / 150 | 0.511 | 0.392 | 0.377 | 0.374 | 0.384 | 0.422 | -0.004 | -0.005 | 0.901 | 0.896 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.515 | 0.422 |
| probability, τ 1, learned threshold | 1 | 2 / 6 / 20 / 150 | 0.511 | 0.392 | 0.377 | 0.374 | 0.384 | 0.421 | -0.004 | -0.005 | 0.901 | 0.896 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.515 | 0.421 |
| probability, τ 1, learned threshold | 1.25 | 2 / 6 / 20 / 150 | 0.511 | 0.392 | 0.377 | 0.375 | 0.384 | 0.421 | -0.004 | -0.005 | 0.901 | 0.896 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.515 | 0.421 |
| probability, τ 1, learned threshold | 1.5 | 2 / 6 / 20 / 150 | 0.511 | 0.392 | 0.377 | 0.375 | 0.384 | 0.421 | -0.004 | -0.005 | 0.901 | 0.896 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.515 | 0.421 |
| probability, τ 1, learned threshold | 2 | 2 / 6 / 20 / 150 | 0.511 | 0.392 | 0.377 | 0.375 | 0.384 | 0.421 | -0.004 | -0.005 | 0.901 | 0.896 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.515 | 0.421 |
| log-probability, τ 0.5, in-batch quantile | 0.1 | 20 / 1 / 14 / 150 | 0.399 | 0.388 | 0.382 | 0.377 | 0.379 | 0.411 | -0.000 | -0.015 | 0.898 | 0.896 | 0.437 | 0.424 | 0.717 | 0.844 | 0.924 | 0.416 | 0.411 |
| log-probability, τ 0.5, in-batch quantile | 0.25 | 14 / 1 / 14 / 150 | 0.394 | 0.382 | 0.378 | 0.378 | 0.378 | 0.402 | -0.005 | -0.024 | 0.896 | 0.891 | 0.433 | 0.420 | 0.720 | 0.844 | 0.923 | 0.407 | 0.402 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 31 / 1 / 31 / 150 | 0.397 | 0.388 | 0.381 | 0.383 | 0.381 | 0.395 | -0.002 | -0.031 | 0.896 | 0.894 | 0.440 | 0.429 | 0.719 | 0.843 | 0.928 | 0.400 | 0.395 |
| log-probability, τ 0.5, in-batch quantile | 0.75 | 58 / 1 / 37 / 150 | 0.394 | 0.388 | 0.382 | 0.381 | 0.382 | 0.395 | -0.001 | -0.031 | 0.896 | 0.899 | 0.439 | 0.434 | 0.719 | 0.838 | 0.928 | 0.400 | 0.395 |
| log-probability, τ 0.5, in-batch quantile | 1 | 22 / 1 / 14 / 150 | 0.396 | 0.388 | 0.389 | 0.385 | 0.388 | 0.389 | +0.006 | -0.037 | 0.899 | 0.899 | 0.435 | 0.436 | 0.710 | 0.843 | 0.924 | 0.394 | 0.389 |
| log-probability, τ 0.5, in-batch quantile | 1.25 | 71 / 1 / 34 / 150 | 0.396 | 0.391 | 0.382 | 0.381 | 0.381 | 0.377 | -0.000 | -0.049 | 0.895 | 0.897 | 0.434 | 0.436 | 0.712 | 0.836 | 0.923 | 0.381 | 0.377 |
| log-probability, τ 0.5, in-batch quantile | 1.5 | 83 / 1 / 88 / 150 | 0.391 | 0.387 | 0.380 | 0.388 | 0.378 | 0.377 | -0.003 | -0.049 | 0.900 | 0.897 | 0.433 | 0.433 | 0.710 | 0.836 | 0.925 | 0.381 | 0.377 |
| log-probability, τ 0.5, in-batch quantile | 2 | 111 / 1 / 37 / 150 | 0.397 | 0.393 | 0.386 | 0.383 | 0.389 | 0.385 | +0.004 | -0.042 | 0.900 | 0.900 | 0.439 | 0.437 | 0.719 | 0.839 | 0.927 | 0.387 | 0.385 |
| probability, τ 0.1, in-batch quantile | 0.1 | 11 / 1 / 11 / 150 | 0.553 | 0.387 | 0.380 | 0.377 | 0.380 | 0.410 | -0.000 | -0.016 | 0.899 | 0.894 | 0.440 | 0.423 | 0.724 | 0.849 | 0.927 | 0.568 | 0.410 |
| probability, τ 0.1, in-batch quantile | 0.25 | 14 / 10 / 14 / 150 | 0.553 | 0.387 | 0.377 | 0.376 | 0.377 | 0.406 | -0.003 | -0.020 | 0.896 | 0.893 | 0.437 | 0.426 | 0.721 | 0.846 | 0.925 | 0.568 | 0.406 |
| probability, τ 0.1, in-batch quantile | 0.5 | 1 / 1 / 14 / 150 | 0.552 | 0.390 | 0.381 | 0.381 | 0.383 | 0.406 | +0.001 | -0.021 | 0.899 | 0.895 | 0.442 | 0.429 | 0.724 | 0.846 | 0.930 | 0.567 | 0.406 |
| probability, τ 0.1, in-batch quantile | 0.75 | 14 / 1 / 14 / 150 | 0.551 | 0.389 | 0.384 | 0.382 | 0.384 | 0.403 | +0.004 | -0.024 | 0.897 | 0.897 | 0.434 | 0.431 | 0.717 | 0.844 | 0.927 | 0.565 | 0.403 |
| probability, τ 0.1, in-batch quantile | 1 | 15 / 11 / 30 / 150 | 0.551 | 0.389 | 0.385 | 0.379 | 0.383 | 0.394 | +0.005 | -0.032 | 0.901 | 0.895 | 0.439 | 0.433 | 0.720 | 0.848 | 0.928 | 0.561 | 0.394 |
| probability, τ 0.1, in-batch quantile | 1.25 | 11 / 1 / 11 / 150 | 0.551 | 0.392 | 0.384 | 0.379 | 0.384 | 0.390 | +0.004 | -0.036 | 0.898 | 0.894 | 0.438 | 0.435 | 0.721 | 0.847 | 0.923 | 0.558 | 0.390 |
| probability, τ 0.1, in-batch quantile | 1.5 | 21 / 1 / 18 / 150 | 0.549 | 0.391 | 0.389 | 0.380 | 0.384 | 0.394 | +0.008 | -0.032 | 0.901 | 0.899 | 0.434 | 0.432 | 0.713 | 0.846 | 0.928 | 0.557 | 0.394 |
| probability, τ 0.1, in-batch quantile | 2 | 16 / 1 / 41 / 150 | 0.548 | 0.399 | 0.395 | 0.379 | 0.389 | 0.387 | +0.015 | -0.039 | 0.900 | 0.895 | 0.429 | 0.432 | 0.714 | 0.838 | 0.923 | 0.550 | 0.387 |
| probability, τ 1, in-batch quantile | 0.1 | 1 / 1 / 11 / 150 | 0.511 | 0.390 | 0.376 | 0.376 | 0.381 | 0.408 | -0.004 | -0.018 | 0.897 | 0.893 | 0.441 | 0.426 | 0.724 | 0.849 | 0.930 | 0.514 | 0.408 |
| probability, τ 1, in-batch quantile | 0.25 | 1 / 1 / 11 / 150 | 0.511 | 0.391 | 0.377 | 0.377 | 0.381 | 0.408 | -0.003 | -0.018 | 0.897 | 0.894 | 0.440 | 0.425 | 0.724 | 0.848 | 0.929 | 0.514 | 0.408 |
| probability, τ 1, in-batch quantile | 0.5 | 1 / 1 / 11 / 150 | 0.511 | 0.391 | 0.377 | 0.377 | 0.380 | 0.409 | -0.003 | -0.017 | 0.897 | 0.894 | 0.440 | 0.422 | 0.724 | 0.848 | 0.929 | 0.514 | 0.409 |
| probability, τ 1, in-batch quantile | 0.75 | 1 / 1 / 11 / 150 | 0.511 | 0.392 | 0.378 | 0.378 | 0.380 | 0.407 | -0.002 | -0.020 | 0.897 | 0.893 | 0.441 | 0.423 | 0.724 | 0.847 | 0.929 | 0.514 | 0.407 |
| probability, τ 1, in-batch quantile | 1 | 1 / 10 / 11 / 150 | 0.511 | 0.392 | 0.377 | 0.380 | 0.381 | 0.405 | -0.004 | -0.021 | 0.897 | 0.892 | 0.441 | 0.424 | 0.724 | 0.847 | 0.929 | 0.514 | 0.405 |
| probability, τ 1, in-batch quantile | 1.25 | 1 / 10 / 20 / 150 | 0.511 | 0.392 | 0.377 | 0.377 | 0.378 | 0.411 | -0.003 | -0.015 | 0.897 | 0.895 | 0.441 | 0.424 | 0.723 | 0.848 | 0.929 | 0.514 | 0.411 |
| probability, τ 1, in-batch quantile | 1.5 | 1 / 10 / 11 / 150 | 0.511 | 0.392 | 0.378 | 0.378 | 0.382 | 0.408 | -0.002 | -0.018 | 0.897 | 0.892 | 0.441 | 0.423 | 0.722 | 0.848 | 0.929 | 0.514 | 0.408 |
| probability, τ 1, in-batch quantile | 2 | 1 / 1 / 14 / 150 | 0.511 | 0.391 | 0.378 | 0.378 | 0.378 | 0.408 | -0.002 | -0.018 | 0.897 | 0.894 | 0.440 | 0.426 | 0.723 | 0.847 | 0.929 | 0.514 | 0.408 |

## α = 0.2 (target coverage 0.8), per-step MLP, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 14 / 500 | 0.256 | 0.250 | | | | 0.801 [0.790, 0.813] | | 0.317 | | | 0.799 [0.787, 0.812] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 1 | 0.254 | 0.248 | | | -0.002 | 0.803 [0.790, 0.814] | | 0.271 | | -0.046 | 0.802 [0.791, 0.814] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 24 | 0.252 | 0.249 | | | -0.001 | 0.803 [0.791, 0.815] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 0.1 | | 14 | 0.251 | 0.250 | | | -0.000 | 0.802 [0.791, 0.814] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 14 | 0.251 | 0.250 | | | -0.000 | 0.802 [0.791, 0.814] | | | | | |
| log-probability, τ 0.5, learned threshold | 1 | 9 | 0.248 | 0.252 | +0.003 [+0.002, +0.005] | +0.004 [+0.002, +0.006] | +0.002 | 0.807 [0.796, 0.819] | 0.1 | 0.269 | -0.002 [-0.003, -0.000] | -0.048 | 0.799 [0.787, 0.811] |
| probability, τ 0.1, learned threshold | 2 | 9 | 0.249 | 0.253 | +0.004 [+0.002, +0.005] | +0.005 [+0.003, +0.007] | +0.003 | 0.806 [0.794, 0.817] | 0.1 | 0.269 | -0.002 [-0.003, -0.000] | -0.048 | 0.800 [0.788, 0.812] |
| probability, τ 1, learned threshold | 1.25 | 9 | 0.251 | 0.251 | +0.001 [-0.001, +0.003] | +0.002 [+0.001, +0.004] | +0.001 | 0.805 [0.793, 0.817] | 0.1 | 0.270 | -0.001 [-0.003, +0.000] | -0.047 | 0.801 [0.788, 0.812] |
| log-probability, τ 0.5, in-batch quantile | 1.5 | 104 | 0.248 | 0.246 | -0.003 [-0.005, -0.001] | -0.002 [-0.004, -0.000] | -0.003 | 0.796 [0.785, 0.809] | 1.5 | 0.247 | -0.024 [-0.027, -0.021] | -0.070 | 0.799 [0.787, 0.811] |
| probability, τ 0.1, in-batch quantile | 0.5 | 16 | 0.250 | 0.250 | +0.000 [-0.002, +0.002] | +0.002 [-0.000, +0.003] | +0.000 | 0.802 [0.790, 0.814] | 1 | 0.248 | -0.023 [-0.026, -0.019] | -0.069 | 0.796 [0.784, 0.807] |
| probability, τ 1, in-batch quantile | 0.1 | 14 | 0.253 | 0.252 | +0.002 [+0.000, +0.004] | +0.003 [+0.002, +0.005] | +0.002 | 0.802 [0.791, 0.814] | 2 | 0.253 | -0.018 [-0.021, -0.016] | -0.064 | 0.798 [0.786, 0.810] |

### α = 0.2 (target coverage 0.8), per-step MLP, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 24 / 1 / 9 / 150 | 0.268 | 0.252 | 0.249 | 0.248 | 0.247 | 0.271 | | | 0.803 | 0.802 | 0.437 | 0.410 | 0.719 | 0.843 | 0.927 | | 0.271 |
| control, selected by the validation soft size of probability, τ 0.1 | | 14 / 1 / 9 / 150 | 0.479 | 0.251 | 0.250 | 0.248 | 0.247 | 0.271 | | | 0.802 | 0.802 | 0.437 | 0.410 | 0.718 | 0.840 | 0.926 | | 0.271 |
| control, selected by the validation soft size of probability, τ 1 | | 14 / 1 / 9 / 150 | 0.502 | 0.251 | 0.250 | 0.248 | 0.247 | 0.271 | | | 0.802 | 0.802 | 0.437 | 0.410 | 0.718 | 0.840 | 0.926 | | 0.271 |
| log-probability, τ 0.5, learned threshold | 0.1 | 13 / 2 / 9 / 150 | 0.268 | 0.252 | 0.247 | 0.248 | 0.251 | 0.269 | -0.002 | -0.002 | 0.800 | 0.799 | 0.440 | 0.409 | 0.721 | 0.845 | 0.928 | 0.281 | 0.269 |
| log-probability, τ 0.5, learned threshold | 0.25 | 29 / 2 / 9 / 150 | 0.268 | 0.252 | 0.250 | 0.248 | 0.251 | 0.269 | +0.001 | -0.001 | 0.799 | 0.800 | 0.437 | 0.409 | 0.717 | 0.839 | 0.926 | 0.281 | 0.269 |
| log-probability, τ 0.5, learned threshold | 0.5 | 9 / 2 / 9 / 150 | 0.267 | 0.250 | 0.251 | 0.248 | 0.251 | 0.271 | +0.002 | +0.000 | 0.806 | 0.801 | 0.441 | 0.409 | 0.716 | 0.843 | 0.926 | 0.283 | 0.271 |
| log-probability, τ 0.5, learned threshold | 0.75 | 9 / 1 / 9 / 150 | 0.266 | 0.249 | 0.252 | 0.250 | 0.252 | 0.272 | +0.003 | +0.001 | 0.807 | 0.801 | 0.441 | 0.409 | 0.716 | 0.842 | 0.926 | 0.285 | 0.272 |
| log-probability, τ 0.5, learned threshold | 1 | 9 / 1 / 9 / 150 | 0.265 | 0.248 | 0.252 | 0.249 | 0.252 | 0.273 | +0.003 | +0.002 | 0.807 | 0.803 | 0.441 | 0.410 | 0.716 | 0.841 | 0.926 | 0.285 | 0.273 |
| log-probability, τ 0.5, learned threshold | 1.25 | 9 / 1 / 9 / 150 | 0.265 | 0.249 | 0.253 | 0.250 | 0.253 | 0.272 | +0.004 | +0.001 | 0.808 | 0.801 | 0.442 | 0.411 | 0.716 | 0.842 | 0.926 | 0.285 | 0.272 |
| log-probability, τ 0.5, learned threshold | 1.5 | 13 / 1 / 9 / 150 | 0.265 | 0.251 | 0.248 | 0.249 | 0.253 | 0.273 | -0.001 | +0.002 | 0.804 | 0.800 | 0.440 | 0.412 | 0.722 | 0.844 | 0.928 | 0.285 | 0.273 |
| log-probability, τ 0.5, learned threshold | 2 | 13 / 1 / 9 / 150 | 0.264 | 0.251 | 0.250 | 0.249 | 0.253 | 0.274 | +0.001 | +0.003 | 0.804 | 0.800 | 0.442 | 0.415 | 0.722 | 0.845 | 0.928 | 0.286 | 0.274 |
| probability, τ 0.1, learned threshold | 0.1 | 9 / 2 / 9 / 150 | 0.478 | 0.251 | 0.251 | 0.249 | 0.251 | 0.269 | +0.001 | -0.002 | 0.804 | 0.800 | 0.441 | 0.409 | 0.716 | 0.843 | 0.926 | 0.515 | 0.269 |
| probability, τ 0.1, learned threshold | 0.25 | 9 / 2 / 9 / 150 | 0.478 | 0.250 | 0.251 | 0.248 | 0.251 | 0.269 | +0.001 | -0.002 | 0.805 | 0.800 | 0.441 | 0.409 | 0.715 | 0.843 | 0.926 | 0.516 | 0.269 |
| probability, τ 0.1, learned threshold | 0.5 | 9 / 2 / 9 / 150 | 0.479 | 0.250 | 0.251 | 0.248 | 0.251 | 0.271 | +0.002 | +0.001 | 0.806 | 0.801 | 0.441 | 0.409 | 0.715 | 0.844 | 0.926 | 0.518 | 0.271 |
| probability, τ 0.1, learned threshold | 0.75 | 9 / 2 / 9 / 150 | 0.480 | 0.250 | 0.252 | 0.248 | 0.252 | 0.271 | +0.002 | +0.001 | 0.806 | 0.801 | 0.441 | 0.409 | 0.715 | 0.843 | 0.926 | 0.519 | 0.271 |
| probability, τ 0.1, learned threshold | 1 | 9 / 2 / 9 / 150 | 0.481 | 0.249 | 0.253 | 0.248 | 0.253 | 0.272 | +0.003 | +0.001 | 0.807 | 0.801 | 0.441 | 0.409 | 0.715 | 0.843 | 0.926 | 0.519 | 0.272 |
| probability, τ 0.1, learned threshold | 1.25 | 9 / 2 / 9 / 150 | 0.483 | 0.250 | 0.253 | 0.249 | 0.253 | 0.272 | +0.003 | +0.002 | 0.807 | 0.801 | 0.441 | 0.410 | 0.715 | 0.843 | 0.926 | 0.521 | 0.272 |
| probability, τ 0.1, learned threshold | 1.5 | 9 / 2 / 9 / 150 | 0.484 | 0.249 | 0.253 | 0.249 | 0.253 | 0.272 | +0.003 | +0.001 | 0.807 | 0.800 | 0.442 | 0.410 | 0.716 | 0.842 | 0.926 | 0.522 | 0.272 |
| probability, τ 0.1, learned threshold | 2 | 9 / 2 / 9 / 150 | 0.485 | 0.249 | 0.253 | 0.248 | 0.253 | 0.273 | +0.004 | +0.003 | 0.806 | 0.802 | 0.441 | 0.410 | 0.715 | 0.842 | 0.926 | 0.524 | 0.273 |
| probability, τ 1, learned threshold | 0.1 | 9 / 2 / 9 / 150 | 0.502 | 0.251 | 0.251 | 0.249 | 0.251 | 0.270 | +0.001 | -0.001 | 0.805 | 0.801 | 0.441 | 0.409 | 0.716 | 0.843 | 0.927 | 0.508 | 0.270 |
| probability, τ 1, learned threshold | 0.25 | 9 / 2 / 9 / 150 | 0.502 | 0.251 | 0.251 | 0.249 | 0.251 | 0.270 | +0.001 | -0.001 | 0.805 | 0.801 | 0.441 | 0.409 | 0.716 | 0.843 | 0.927 | 0.508 | 0.270 |
| probability, τ 1, learned threshold | 0.5 | 9 / 2 / 9 / 150 | 0.502 | 0.251 | 0.251 | 0.249 | 0.251 | 0.270 | +0.001 | -0.001 | 0.805 | 0.801 | 0.441 | 0.409 | 0.716 | 0.843 | 0.927 | 0.508 | 0.270 |
| probability, τ 1, learned threshold | 0.75 | 9 / 2 / 9 / 150 | 0.502 | 0.251 | 0.251 | 0.249 | 0.251 | 0.270 | +0.001 | -0.001 | 0.805 | 0.801 | 0.441 | 0.409 | 0.716 | 0.843 | 0.927 | 0.508 | 0.270 |
| probability, τ 1, learned threshold | 1 | 9 / 2 / 9 / 150 | 0.502 | 0.251 | 0.251 | 0.249 | 0.251 | 0.270 | +0.001 | -0.001 | 0.805 | 0.800 | 0.441 | 0.409 | 0.716 | 0.843 | 0.927 | 0.508 | 0.270 |
| probability, τ 1, learned threshold | 1.25 | 9 / 2 / 9 / 150 | 0.502 | 0.251 | 0.251 | 0.249 | 0.251 | 0.270 | +0.001 | -0.001 | 0.805 | 0.800 | 0.441 | 0.409 | 0.716 | 0.843 | 0.927 | 0.508 | 0.270 |
| probability, τ 1, learned threshold | 1.5 | 9 / 2 / 9 / 150 | 0.502 | 0.251 | 0.251 | 0.249 | 0.251 | 0.270 | +0.001 | -0.001 | 0.805 | 0.800 | 0.441 | 0.408 | 0.716 | 0.843 | 0.927 | 0.508 | 0.270 |
| probability, τ 1, learned threshold | 2 | 9 / 2 / 9 / 150 | 0.502 | 0.251 | 0.251 | 0.249 | 0.251 | 0.270 | +0.001 | -0.001 | 0.805 | 0.800 | 0.441 | 0.408 | 0.716 | 0.843 | 0.927 | 0.508 | 0.270 |
| log-probability, τ 0.5, in-batch quantile | 0.1 | 44 / 1 / 9 / 150 | 0.268 | 0.252 | 0.252 | 0.249 | 0.255 | 0.255 | +0.003 | -0.016 | 0.796 | 0.798 | 0.429 | 0.421 | 0.712 | 0.839 | 0.927 | 0.268 | 0.255 |
| log-probability, τ 0.5, in-batch quantile | 0.25 | 44 / 1 / 44 / 150 | 0.267 | 0.252 | 0.253 | 0.248 | 0.253 | 0.255 | +0.004 | -0.016 | 0.798 | 0.799 | 0.434 | 0.422 | 0.718 | 0.837 | 0.927 | 0.268 | 0.255 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 28 / 1 / 28 / 150 | 0.264 | 0.249 | 0.252 | 0.247 | 0.252 | 0.257 | +0.003 | -0.014 | 0.807 | 0.804 | 0.429 | 0.421 | 0.717 | 0.843 | 0.928 | 0.269 | 0.257 |
| log-probability, τ 0.5, in-batch quantile | 0.75 | 51 / 1 / 51 / 150 | 0.264 | 0.251 | 0.251 | 0.246 | 0.251 | 0.252 | +0.002 | -0.019 | 0.802 | 0.801 | 0.436 | 0.434 | 0.716 | 0.841 | 0.923 | 0.264 | 0.252 |
| log-probability, τ 0.5, in-batch quantile | 1 | 50 / 1 / 50 / 150 | 0.262 | 0.250 | 0.254 | 0.247 | 0.254 | 0.248 | +0.005 | -0.022 | 0.807 | 0.800 | 0.437 | 0.435 | 0.710 | 0.841 | 0.923 | 0.261 | 0.248 |
| log-probability, τ 0.5, in-batch quantile | 1.25 | 94 / 1 / 94 / 150 | 0.263 | 0.251 | 0.248 | 0.250 | 0.248 | 0.245 | -0.001 | -0.025 | 0.801 | 0.797 | 0.434 | 0.440 | 0.715 | 0.840 | 0.926 | 0.257 | 0.245 |
| log-probability, τ 0.5, in-batch quantile | 1.5 | 104 / 1 / 89 / 150 | 0.259 | 0.248 | 0.246 | 0.249 | 0.246 | 0.247 | -0.003 | -0.024 | 0.796 | 0.799 | 0.438 | 0.437 | 0.715 | 0.844 | 0.924 | 0.258 | 0.247 |
| log-probability, τ 0.5, in-batch quantile | 2 | 50 / 1 / 50 / 150 | 0.260 | 0.251 | 0.254 | 0.248 | 0.254 | 0.247 | +0.005 | -0.024 | 0.799 | 0.800 | 0.433 | 0.435 | 0.715 | 0.839 | 0.924 | 0.257 | 0.247 |
| probability, τ 0.1, in-batch quantile | 0.1 | 14 / 1 / 9 / 150 | 0.477 | 0.253 | 0.254 | 0.250 | 0.253 | 0.255 | +0.004 | -0.015 | 0.805 | 0.796 | 0.435 | 0.421 | 0.715 | 0.842 | 0.925 | 0.494 | 0.255 |
| probability, τ 0.1, in-batch quantile | 0.25 | 10 / 1 / 9 / 150 | 0.475 | 0.253 | 0.248 | 0.249 | 0.251 | 0.253 | -0.001 | -0.017 | 0.796 | 0.798 | 0.437 | 0.419 | 0.716 | 0.841 | 0.927 | 0.490 | 0.253 |
| probability, τ 0.1, in-batch quantile | 0.5 | 16 / 1 / 16 / 150 | 0.471 | 0.250 | 0.250 | 0.247 | 0.250 | 0.252 | +0.000 | -0.019 | 0.802 | 0.797 | 0.438 | 0.428 | 0.714 | 0.841 | 0.926 | 0.484 | 0.252 |
| probability, τ 0.1, in-batch quantile | 0.75 | 17 / 1 / 66 / 150 | 0.469 | 0.254 | 0.250 | 0.249 | 0.255 | 0.248 | +0.001 | -0.023 | 0.801 | 0.800 | 0.436 | 0.431 | 0.715 | 0.844 | 0.926 | 0.475 | 0.248 |
| probability, τ 0.1, in-batch quantile | 1 | 32 / 1 / 111 / 150 | 0.466 | 0.253 | 0.252 | 0.248 | 0.250 | 0.248 | +0.002 | -0.023 | 0.801 | 0.796 | 0.431 | 0.434 | 0.714 | 0.844 | 0.925 | 0.469 | 0.248 |
| probability, τ 0.1, in-batch quantile | 1.25 | 46 / 1 / 101 / 150 | 0.464 | 0.255 | 0.257 | 0.247 | 0.253 | 0.250 | +0.008 | -0.021 | 0.806 | 0.801 | 0.431 | 0.430 | 0.715 | 0.841 | 0.927 | 0.466 | 0.250 |
| probability, τ 0.1, in-batch quantile | 1.5 | 42 / 1 / 79 / 150 | 0.460 | 0.257 | 0.253 | 0.247 | 0.253 | 0.251 | +0.003 | -0.020 | 0.799 | 0.799 | 0.427 | 0.432 | 0.712 | 0.839 | 0.925 | 0.462 | 0.251 |
| probability, τ 0.1, in-batch quantile | 2 | 52 / 1 / 1 / 150 | 0.454 | 0.261 | 0.253 | 0.248 | 0.248 | 0.250 | +0.004 | -0.021 | 0.796 | 0.798 | 0.426 | 0.431 | 0.710 | 0.836 | 0.926 | 0.451 | 0.250 |
| probability, τ 1, in-batch quantile | 0.1 | 14 / 1 / 20 / 150 | 0.502 | 0.253 | 0.252 | 0.250 | 0.252 | 0.256 | +0.002 | -0.015 | 0.802 | 0.798 | 0.435 | 0.423 | 0.717 | 0.841 | 0.925 | 0.505 | 0.256 |
| probability, τ 1, in-batch quantile | 0.25 | 14 / 1 / 9 / 150 | 0.502 | 0.253 | 0.252 | 0.249 | 0.254 | 0.256 | +0.002 | -0.014 | 0.802 | 0.799 | 0.435 | 0.423 | 0.718 | 0.841 | 0.925 | 0.505 | 0.256 |
| probability, τ 1, in-batch quantile | 0.5 | 14 / 1 / 44 / 150 | 0.502 | 0.253 | 0.252 | 0.249 | 0.252 | 0.256 | +0.002 | -0.015 | 0.802 | 0.799 | 0.436 | 0.421 | 0.717 | 0.842 | 0.926 | 0.505 | 0.256 |
| probability, τ 1, in-batch quantile | 0.75 | 14 / 1 / 9 / 150 | 0.502 | 0.254 | 0.251 | 0.249 | 0.254 | 0.255 | +0.001 | -0.016 | 0.802 | 0.797 | 0.436 | 0.422 | 0.715 | 0.841 | 0.924 | 0.505 | 0.255 |
| probability, τ 1, in-batch quantile | 1 | 14 / 1 / 27 / 150 | 0.501 | 0.255 | 0.252 | 0.250 | 0.249 | 0.256 | +0.002 | -0.015 | 0.802 | 0.797 | 0.437 | 0.421 | 0.716 | 0.841 | 0.926 | 0.505 | 0.256 |
| probability, τ 1, in-batch quantile | 1.25 | 14 / 1 / 16 / 150 | 0.501 | 0.255 | 0.255 | 0.249 | 0.251 | 0.254 | +0.005 | -0.017 | 0.805 | 0.797 | 0.437 | 0.423 | 0.714 | 0.843 | 0.925 | 0.504 | 0.254 |
| probability, τ 1, in-batch quantile | 1.5 | 12 / 1 / 43 / 150 | 0.501 | 0.256 | 0.251 | 0.249 | 0.251 | 0.254 | +0.001 | -0.016 | 0.802 | 0.798 | 0.438 | 0.420 | 0.719 | 0.843 | 0.926 | 0.504 | 0.254 |
| probability, τ 1, in-batch quantile | 2 | 14 / 1 / 8 / 150 | 0.501 | 0.255 | 0.253 | 0.249 | 0.253 | 0.253 | +0.004 | -0.018 | 0.805 | 0.798 | 0.437 | 0.422 | 0.716 | 0.842 | 0.925 | 0.504 | 0.253 |

## α = 0.2 (target coverage 0.8), 1-layer Transformer, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 17 / 500 | 0.253 | 0.245 | | | | 0.803 [0.792, 0.815] | | 0.295 | | | 0.805 [0.793, 0.817] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 1 | 0.253 | 0.246 | | | +0.001 | 0.805 [0.794, 0.816] | | 0.273 | | -0.022 | 0.796 [0.784, 0.808] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 9 | 0.246 | 0.245 | | | +0.001 | 0.801 [0.789, 0.812] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 0.1 | | 12 | 0.247 | 0.248 | | | +0.003 | 0.802 [0.790, 0.814] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 1 | 0.253 | 0.246 | | | +0.001 | 0.805 [0.794, 0.816] | | | | | |
| log-probability, τ 0.5, learned threshold | 1.5 | 9 | 0.244 | 0.245 | -0.000 [-0.002, +0.001] | -0.000 [-0.002, +0.002] | +0.000 | 0.806 [0.795, 0.818] | 0.5 | 0.279 | +0.006 [+0.004, +0.008] | -0.016 | 0.800 [0.787, 0.812] |
| probability, τ 0.1, learned threshold | 2 | 2 | 0.248 | 0.245 | -0.003 [-0.005, -0.001] | -0.000 [-0.002, +0.001] | +0.000 | 0.805 [0.793, 0.816] | 0.25 | 0.278 | +0.005 [+0.003, +0.007] | -0.017 | 0.798 [0.786, 0.811] |
| probability, τ 1, learned threshold | 0.1 | 2 | 0.248 | 0.245 | -0.000 [-0.002, +0.001] | -0.000 [-0.002, +0.001] | +0.000 | 0.803 [0.792, 0.815] | 1.25 | 0.279 | +0.005 [+0.003, +0.007] | -0.017 | 0.799 [0.787, 0.813] |
| log-probability, τ 0.5, in-batch quantile | 0.1 | 15 | 0.245 | 0.241 | -0.004 [-0.006, -0.002] | -0.004 [-0.006, -0.002] | -0.003 | 0.793 [0.781, 0.805] | 1.5 | 0.246 | -0.027 [-0.030, -0.024] | -0.049 | 0.793 [0.781, 0.805] |
| probability, τ 0.1, in-batch quantile | 0.1 | 10 | 0.247 | 0.243 | -0.005 [-0.007, -0.003] | -0.003 [-0.004, -0.001] | -0.002 | 0.798 [0.786, 0.809] | 1.5 | 0.247 | -0.026 [-0.030, -0.023] | -0.048 | 0.799 [0.787, 0.811] |
| probability, τ 1, in-batch quantile | 0.5 | 10 | 0.246 | 0.243 | -0.003 [-0.004, -0.001] | -0.003 [-0.004, -0.001] | -0.002 | 0.797 [0.786, 0.809] | 1.5 | 0.262 | -0.011 [-0.014, -0.009] | -0.033 | 0.794 [0.782, 0.806] |

### α = 0.2 (target coverage 0.8), 1-layer Transformer, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 9 / 1 / 9 / 150 | 0.263 | 0.246 | 0.245 | 0.246 | 0.245 | 0.273 | | | 0.801 | 0.796 | 0.438 | 0.416 | 0.722 | 0.846 | 0.925 | | 0.273 |
| control, selected by the validation soft size of probability, τ 0.1 | | 12 / 1 / 9 / 150 | 0.488 | 0.247 | 0.248 | 0.246 | 0.245 | 0.273 | | | 0.802 | 0.796 | 0.432 | 0.416 | 0.718 | 0.842 | 0.925 | | 0.273 |
| control, selected by the validation soft size of probability, τ 1 | | 1 / 1 / 9 / 150 | 0.504 | 0.253 | 0.246 | 0.246 | 0.245 | 0.273 | | | 0.805 | 0.796 | 0.437 | 0.416 | 0.724 | 0.847 | 0.928 | | 0.273 |
| log-probability, τ 0.5, learned threshold | 0.1 | 9 / 6 / 9 / 150 | 0.264 | 0.246 | 0.244 | 0.246 | 0.244 | 0.277 | -0.001 | +0.004 | 0.805 | 0.798 | 0.439 | 0.419 | 0.722 | 0.845 | 0.926 | 0.283 | 0.277 |
| log-probability, τ 0.5, learned threshold | 0.25 | 9 / 6 / 9 / 150 | 0.263 | 0.246 | 0.244 | 0.245 | 0.244 | 0.278 | -0.002 | +0.005 | 0.804 | 0.798 | 0.440 | 0.419 | 0.721 | 0.845 | 0.926 | 0.283 | 0.278 |
| log-probability, τ 0.5, learned threshold | 0.5 | 9 / 6 / 9 / 150 | 0.262 | 0.246 | 0.244 | 0.245 | 0.244 | 0.279 | -0.002 | +0.006 | 0.804 | 0.800 | 0.439 | 0.419 | 0.721 | 0.846 | 0.927 | 0.285 | 0.279 |
| log-probability, τ 0.5, learned threshold | 0.75 | 10 / 1 / 10 / 150 | 0.262 | 0.245 | 0.242 | 0.245 | 0.242 | 0.281 | -0.003 | +0.007 | 0.801 | 0.801 | 0.438 | 0.418 | 0.721 | 0.847 | 0.927 | 0.286 | 0.281 |
| log-probability, τ 0.5, learned threshold | 1 | 9 / 1 / 9 / 150 | 0.261 | 0.245 | 0.244 | 0.244 | 0.244 | 0.281 | -0.001 | +0.007 | 0.804 | 0.801 | 0.439 | 0.419 | 0.721 | 0.846 | 0.927 | 0.287 | 0.281 |
| log-probability, τ 0.5, learned threshold | 1.25 | 9 / 1 / 9 / 150 | 0.261 | 0.246 | 0.245 | 0.244 | 0.245 | 0.280 | -0.001 | +0.006 | 0.805 | 0.801 | 0.439 | 0.419 | 0.721 | 0.846 | 0.927 | 0.287 | 0.280 |
| log-probability, τ 0.5, learned threshold | 1.5 | 9 / 1 / 9 / 150 | 0.260 | 0.244 | 0.245 | 0.243 | 0.245 | 0.280 | -0.000 | +0.006 | 0.806 | 0.799 | 0.439 | 0.418 | 0.721 | 0.846 | 0.928 | 0.287 | 0.280 |
| log-probability, τ 0.5, learned threshold | 2 | 9 / 1 / 10 / 150 | 0.260 | 0.246 | 0.246 | 0.243 | 0.241 | 0.280 | +0.000 | +0.007 | 0.806 | 0.801 | 0.438 | 0.418 | 0.722 | 0.847 | 0.928 | 0.288 | 0.280 |
| probability, τ 0.1, learned threshold | 0.1 | 2 / 6 / 9 / 150 | 0.486 | 0.248 | 0.245 | 0.246 | 0.244 | 0.278 | -0.003 | +0.005 | 0.803 | 0.799 | 0.442 | 0.419 | 0.725 | 0.847 | 0.930 | 0.540 | 0.278 |
| probability, τ 0.1, learned threshold | 0.25 | 2 / 6 / 9 / 150 | 0.487 | 0.249 | 0.245 | 0.246 | 0.244 | 0.278 | -0.003 | +0.005 | 0.802 | 0.798 | 0.442 | 0.419 | 0.725 | 0.847 | 0.929 | 0.540 | 0.278 |
| probability, τ 0.1, learned threshold | 0.5 | 2 / 6 / 9 / 150 | 0.488 | 0.249 | 0.246 | 0.245 | 0.243 | 0.280 | -0.002 | +0.006 | 0.804 | 0.799 | 0.443 | 0.420 | 0.725 | 0.847 | 0.930 | 0.541 | 0.280 |
| probability, τ 0.1, learned threshold | 0.75 | 2 / 6 / 9 / 150 | 0.489 | 0.249 | 0.245 | 0.245 | 0.243 | 0.279 | -0.003 | +0.006 | 0.803 | 0.799 | 0.443 | 0.420 | 0.725 | 0.847 | 0.929 | 0.541 | 0.279 |
| probability, τ 0.1, learned threshold | 1 | 2 / 2 / 9 / 150 | 0.490 | 0.249 | 0.246 | 0.246 | 0.243 | 0.280 | -0.002 | +0.006 | 0.804 | 0.800 | 0.443 | 0.420 | 0.725 | 0.847 | 0.929 | 0.541 | 0.280 |
| probability, τ 0.1, learned threshold | 1.25 | 2 / 2 / 9 / 150 | 0.491 | 0.249 | 0.245 | 0.245 | 0.243 | 0.281 | -0.003 | +0.008 | 0.803 | 0.801 | 0.443 | 0.420 | 0.726 | 0.847 | 0.929 | 0.542 | 0.281 |
| probability, τ 0.1, learned threshold | 1.5 | 2 / 2 / 9 / 150 | 0.492 | 0.249 | 0.246 | 0.246 | 0.243 | 0.280 | -0.002 | +0.007 | 0.804 | 0.801 | 0.443 | 0.420 | 0.725 | 0.847 | 0.929 | 0.542 | 0.280 |
| probability, τ 0.1, learned threshold | 2 | 2 / 2 / 6 / 150 | 0.493 | 0.248 | 0.245 | 0.245 | 0.245 | 0.281 | -0.003 | +0.008 | 0.805 | 0.803 | 0.443 | 0.420 | 0.725 | 0.847 | 0.929 | 0.543 | 0.281 |
| probability, τ 1, learned threshold | 0.1 | 2 / 6 / 9 / 150 | 0.503 | 0.248 | 0.245 | 0.246 | 0.244 | 0.279 | -0.000 | +0.005 | 0.803 | 0.799 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.512 | 0.279 |
| probability, τ 1, learned threshold | 0.25 | 2 / 6 / 9 / 150 | 0.503 | 0.248 | 0.245 | 0.246 | 0.244 | 0.279 | -0.000 | +0.005 | 0.803 | 0.799 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.512 | 0.279 |
| probability, τ 1, learned threshold | 0.5 | 2 / 6 / 9 / 150 | 0.503 | 0.248 | 0.245 | 0.246 | 0.244 | 0.279 | -0.000 | +0.005 | 0.803 | 0.799 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.512 | 0.279 |
| probability, τ 1, learned threshold | 0.75 | 2 / 6 / 9 / 150 | 0.503 | 0.248 | 0.245 | 0.246 | 0.244 | 0.279 | -0.000 | +0.005 | 0.803 | 0.799 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.512 | 0.279 |
| probability, τ 1, learned threshold | 1 | 2 / 6 / 9 / 150 | 0.503 | 0.248 | 0.245 | 0.246 | 0.244 | 0.279 | -0.000 | +0.005 | 0.803 | 0.799 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.512 | 0.279 |
| probability, τ 1, learned threshold | 1.25 | 2 / 6 / 9 / 150 | 0.503 | 0.248 | 0.245 | 0.246 | 0.244 | 0.279 | -0.000 | +0.005 | 0.803 | 0.799 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.512 | 0.279 |
| probability, τ 1, learned threshold | 1.5 | 2 / 6 / 9 / 150 | 0.503 | 0.248 | 0.245 | 0.246 | 0.244 | 0.279 | -0.000 | +0.005 | 0.803 | 0.799 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.512 | 0.279 |
| probability, τ 1, learned threshold | 2 | 2 / 6 / 9 / 150 | 0.503 | 0.248 | 0.245 | 0.247 | 0.244 | 0.279 | -0.000 | +0.005 | 0.803 | 0.799 | 0.442 | 0.419 | 0.724 | 0.847 | 0.930 | 0.512 | 0.279 |
| log-probability, τ 0.5, in-batch quantile | 0.1 | 15 / 1 / 15 / 150 | 0.261 | 0.245 | 0.241 | 0.246 | 0.241 | 0.269 | -0.004 | -0.005 | 0.793 | 0.800 | 0.437 | 0.425 | 0.720 | 0.844 | 0.925 | 0.275 | 0.269 |
| log-probability, τ 0.5, in-batch quantile | 0.25 | 27 / 1 / 18 / 150 | 0.262 | 0.248 | 0.243 | 0.243 | 0.245 | 0.268 | -0.002 | -0.006 | 0.794 | 0.800 | 0.434 | 0.425 | 0.717 | 0.840 | 0.926 | 0.274 | 0.268 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 31 / 1 / 21 / 150 | 0.261 | 0.249 | 0.244 | 0.245 | 0.245 | 0.265 | -0.002 | -0.008 | 0.798 | 0.800 | 0.438 | 0.426 | 0.716 | 0.843 | 0.923 | 0.271 | 0.265 |
| log-probability, τ 0.5, in-batch quantile | 0.75 | 11 / 1 / 11 / 150 | 0.260 | 0.246 | 0.243 | 0.244 | 0.243 | 0.258 | -0.002 | -0.015 | 0.801 | 0.795 | 0.437 | 0.427 | 0.719 | 0.845 | 0.926 | 0.266 | 0.258 |
| log-probability, τ 0.5, in-batch quantile | 1 | 42 / 1 / 42 / 150 | 0.261 | 0.249 | 0.244 | 0.245 | 0.244 | 0.254 | -0.001 | -0.019 | 0.796 | 0.797 | 0.435 | 0.431 | 0.710 | 0.838 | 0.923 | 0.262 | 0.254 |
| log-probability, τ 0.5, in-batch quantile | 1.25 | 44 / 1 / 23 / 150 | 0.260 | 0.249 | 0.245 | 0.246 | 0.247 | 0.246 | -0.000 | -0.027 | 0.797 | 0.793 | 0.431 | 0.430 | 0.716 | 0.837 | 0.924 | 0.255 | 0.246 |
| log-probability, τ 0.5, in-batch quantile | 1.5 | 74 / 1 / 71 / 150 | 0.258 | 0.249 | 0.242 | 0.242 | 0.243 | 0.246 | -0.003 | -0.027 | 0.789 | 0.793 | 0.428 | 0.432 | 0.711 | 0.835 | 0.926 | 0.254 | 0.246 |
| log-probability, τ 0.5, in-batch quantile | 2 | 61 / 1 / 59 / 150 | 0.258 | 0.249 | 0.242 | 0.245 | 0.245 | 0.244 | -0.004 | -0.029 | 0.792 | 0.795 | 0.438 | 0.434 | 0.715 | 0.837 | 0.923 | 0.251 | 0.244 |
| probability, τ 0.1, in-batch quantile | 0.1 | 10 / 1 / 15 / 150 | 0.483 | 0.247 | 0.243 | 0.246 | 0.239 | 0.268 | -0.005 | -0.006 | 0.798 | 0.800 | 0.439 | 0.424 | 0.716 | 0.845 | 0.928 | 0.524 | 0.268 |
| probability, τ 0.1, in-batch quantile | 0.25 | 10 / 1 / 15 / 150 | 0.482 | 0.248 | 0.242 | 0.244 | 0.238 | 0.263 | -0.005 | -0.010 | 0.798 | 0.797 | 0.438 | 0.427 | 0.718 | 0.845 | 0.927 | 0.519 | 0.263 |
| probability, τ 0.1, in-batch quantile | 0.5 | 10 / 1 / 24 / 150 | 0.481 | 0.250 | 0.247 | 0.245 | 0.248 | 0.257 | -0.001 | -0.016 | 0.803 | 0.800 | 0.436 | 0.424 | 0.717 | 0.843 | 0.928 | 0.507 | 0.257 |
| probability, τ 0.1, in-batch quantile | 0.75 | 14 / 10 / 27 / 150 | 0.477 | 0.248 | 0.249 | 0.242 | 0.247 | 0.253 | +0.002 | -0.020 | 0.806 | 0.799 | 0.438 | 0.431 | 0.721 | 0.848 | 0.928 | 0.496 | 0.253 |
| probability, τ 0.1, in-batch quantile | 1 | 31 / 1 / 31 / 150 | 0.475 | 0.249 | 0.252 | 0.246 | 0.252 | 0.250 | +0.004 | -0.024 | 0.800 | 0.797 | 0.431 | 0.437 | 0.714 | 0.841 | 0.925 | 0.485 | 0.250 |
| probability, τ 0.1, in-batch quantile | 1.25 | 34 / 1 / 71 / 150 | 0.470 | 0.254 | 0.253 | 0.244 | 0.257 | 0.250 | +0.005 | -0.024 | 0.798 | 0.801 | 0.434 | 0.431 | 0.717 | 0.841 | 0.926 | 0.478 | 0.250 |
| probability, τ 0.1, in-batch quantile | 1.5 | 23 / 20 / 23 / 150 | 0.465 | 0.248 | 0.249 | 0.247 | 0.249 | 0.247 | +0.001 | -0.026 | 0.800 | 0.799 | 0.437 | 0.435 | 0.714 | 0.844 | 0.928 | 0.469 | 0.247 |
| probability, τ 0.1, in-batch quantile | 2 | 67 / 1 / 105 / 150 | 0.456 | 0.251 | 0.244 | 0.245 | 0.247 | 0.243 | -0.004 | -0.030 | 0.793 | 0.792 | 0.433 | 0.435 | 0.718 | 0.839 | 0.926 | 0.453 | 0.243 |
| probability, τ 1, in-batch quantile | 0.1 | 10 / 1 / 15 / 150 | 0.503 | 0.248 | 0.242 | 0.246 | 0.240 | 0.269 | -0.003 | -0.004 | 0.797 | 0.799 | 0.439 | 0.425 | 0.715 | 0.843 | 0.928 | 0.510 | 0.269 |
| probability, τ 1, in-batch quantile | 0.25 | 10 / 1 / 15 / 150 | 0.503 | 0.247 | 0.243 | 0.246 | 0.240 | 0.268 | -0.003 | -0.005 | 0.797 | 0.799 | 0.439 | 0.424 | 0.716 | 0.842 | 0.928 | 0.510 | 0.268 |
| probability, τ 1, in-batch quantile | 0.5 | 10 / 1 / 10 / 150 | 0.503 | 0.246 | 0.243 | 0.246 | 0.243 | 0.266 | -0.003 | -0.008 | 0.797 | 0.795 | 0.438 | 0.424 | 0.716 | 0.842 | 0.929 | 0.509 | 0.266 |
| probability, τ 1, in-batch quantile | 0.75 | 10 / 10 / 15 / 150 | 0.503 | 0.248 | 0.241 | 0.241 | 0.243 | 0.269 | -0.004 | -0.005 | 0.795 | 0.799 | 0.438 | 0.425 | 0.717 | 0.842 | 0.929 | 0.509 | 0.269 |
| probability, τ 1, in-batch quantile | 1 | 10 / 10 / 15 / 150 | 0.503 | 0.249 | 0.242 | 0.242 | 0.241 | 0.269 | -0.003 | -0.004 | 0.797 | 0.802 | 0.436 | 0.423 | 0.718 | 0.842 | 0.928 | 0.509 | 0.269 |
| probability, τ 1, in-batch quantile | 1.25 | 10 / 1 / 16 / 150 | 0.503 | 0.248 | 0.241 | 0.245 | 0.245 | 0.264 | -0.004 | -0.009 | 0.796 | 0.796 | 0.439 | 0.424 | 0.718 | 0.842 | 0.928 | 0.509 | 0.264 |
| probability, τ 1, in-batch quantile | 1.5 | 10 / 10 / 18 / 150 | 0.503 | 0.249 | 0.240 | 0.240 | 0.243 | 0.262 | -0.006 | -0.011 | 0.795 | 0.794 | 0.437 | 0.425 | 0.718 | 0.845 | 0.930 | 0.509 | 0.262 |
| probability, τ 1, in-batch quantile | 2 | 15 / 10 / 15 / 150 | 0.503 | 0.247 | 0.245 | 0.243 | 0.245 | 0.263 | -0.000 | -0.011 | 0.797 | 0.792 | 0.436 | 0.425 | 0.719 | 0.841 | 0.925 | 0.508 | 0.263 |

## Convergence

37 of 294 runs have a training loss that does not meet the 1% rule (relative change of the mean of the last 10% of epochs against the 10% before); the absolute change is given beside it, since a loss near zero can fail the relative rule on noise alone.

| Scorer | α | Arm | Weight | Epochs | Cls: first N | Cls: stays from N | Cls: rel. change, last 10% | Cls: abs. change, last 10% | Cls: converged (1% rule) | Size: first N | Size: stays from N | Size: rel. change, last 10% | Size: abs. change, last 10% | Size: converged (1% rule) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 0.05 | cross-entropy continued (control) |  | 150 | 10 | 122 | 0.18% | -0.0024 | yes | not trained | | | |  |
| per-step MLP | 0.05 | log-probability, τ 0.5, learned threshold | 0.1 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 142 | 1.00% | -0.0035 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, learned threshold | 0.25 | 150 | 10 | 96 | 0.01% | +0.0001 | yes | 10 | never | 1.02% | -0.0035 | **no** |
| per-step MLP | 0.05 | log-probability, τ 0.5, learned threshold | 0.5 | 150 | 10 | 96 | 0.00% | -0.0000 | yes | 10 | never | 1.12% | -0.0039 | **no** |
| per-step MLP | 0.05 | log-probability, τ 0.5, learned threshold | 0.75 | 150 | 10 | 93 | 0.02% | -0.0002 | yes | 10 | never | 1.10% | -0.0038 | **no** |
| per-step MLP | 0.05 | log-probability, τ 0.5, learned threshold | 1 | 150 | 10 | 93 | 0.03% | -0.0004 | yes | 10 | 124 | 0.89% | -0.0030 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, learned threshold | 1.25 | 150 | 10 | 92 | 0.05% | -0.0007 | yes | 10 | 122 | 0.82% | -0.0028 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, learned threshold | 1.5 | 150 | 10 | 92 | 0.05% | -0.0008 | yes | 11 | 139 | 0.66% | -0.0022 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, learned threshold | 2 | 150 | 10 | 92 | 0.03% | -0.0005 | yes | 11 | 144 | 0.63% | -0.0022 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, learned threshold | 0.1 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 86 | 0.24% | -0.0013 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, learned threshold | 0.25 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 86 | 0.21% | -0.0011 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, learned threshold | 0.5 | 150 | 10 | 100 | 0.01% | +0.0002 | yes | 10 | 86 | 0.17% | -0.0009 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, learned threshold | 0.75 | 150 | 10 | 100 | 0.01% | +0.0002 | yes | 10 | 84 | 0.19% | -0.0011 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, learned threshold | 1 | 150 | 10 | 100 | 0.01% | +0.0002 | yes | 10 | 84 | 0.19% | -0.0011 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, learned threshold | 1.25 | 150 | 10 | 100 | 0.02% | +0.0002 | yes | 10 | 84 | 0.20% | -0.0011 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, learned threshold | 1.5 | 150 | 10 | 100 | 0.02% | +0.0002 | yes | 10 | 84 | 0.20% | -0.0011 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, learned threshold | 2 | 150 | 10 | 100 | 0.02% | +0.0003 | yes | 10 | 84 | 0.19% | -0.0011 | yes |
| per-step MLP | 0.05 | probability, τ 1, learned threshold | 0.1 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.03% | -0.0001 | yes |
| per-step MLP | 0.05 | probability, τ 1, learned threshold | 0.25 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.03% | -0.0001 | yes |
| per-step MLP | 0.05 | probability, τ 1, learned threshold | 0.5 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.03% | -0.0001 | yes |
| per-step MLP | 0.05 | probability, τ 1, learned threshold | 0.75 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.03% | -0.0001 | yes |
| per-step MLP | 0.05 | probability, τ 1, learned threshold | 1 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.03% | -0.0001 | yes |
| per-step MLP | 0.05 | probability, τ 1, learned threshold | 1.25 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.03% | -0.0001 | yes |
| per-step MLP | 0.05 | probability, τ 1, learned threshold | 1.5 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.03% | -0.0001 | yes |
| per-step MLP | 0.05 | probability, τ 1, learned threshold | 2 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.03% | -0.0001 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, in-batch quantile | 0.1 | 150 | 10 | 92 | 0.37% | +0.0053 | yes | 16 | 118 | 0.65% | -0.0026 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, in-batch quantile | 0.25 | 150 | 10 | 92 | 0.37% | +0.0053 | yes | 16 | 101 | 0.42% | -0.0017 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, in-batch quantile | 0.5 | 150 | 10 | 92 | 0.32% | +0.0048 | yes | 11 | 116 | 0.74% | -0.0030 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, in-batch quantile | 0.75 | 150 | 10 | 92 | 0.26% | +0.0040 | yes | 13 | 118 | 0.70% | -0.0029 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, in-batch quantile | 1 | 150 | 10 | 92 | 0.20% | +0.0031 | yes | 10 | 117 | 0.57% | -0.0024 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, in-batch quantile | 1.25 | 150 | 10 | 91 | 0.18% | +0.0029 | yes | 13 | 127 | 0.60% | -0.0026 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, in-batch quantile | 1.5 | 150 | 10 | 92 | 0.18% | +0.0029 | yes | 13 | 127 | 0.77% | -0.0034 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, in-batch quantile | 2 | 150 | 10 | 91 | 0.19% | +0.0032 | yes | 10 | 150 | 0.97% | -0.0043 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, in-batch quantile | 0.1 | 150 | 10 | 92 | 0.38% | +0.0054 | yes | 10 | 10 | 0.24% | -0.0013 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, in-batch quantile | 0.25 | 150 | 10 | 92 | 0.37% | +0.0054 | yes | 10 | 10 | 0.23% | -0.0013 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, in-batch quantile | 0.5 | 150 | 10 | 92 | 0.38% | +0.0055 | yes | 10 | 10 | 0.24% | -0.0013 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, in-batch quantile | 0.75 | 150 | 10 | 92 | 0.36% | +0.0052 | yes | 10 | 10 | 0.22% | -0.0012 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, in-batch quantile | 1 | 150 | 10 | 92 | 0.31% | +0.0046 | yes | 10 | 10 | 0.18% | -0.0010 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, in-batch quantile | 1.25 | 150 | 10 | 92 | 0.31% | +0.0046 | yes | 10 | 10 | 0.15% | -0.0008 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, in-batch quantile | 1.5 | 150 | 10 | 92 | 0.31% | +0.0047 | yes | 10 | 10 | 0.23% | -0.0013 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, in-batch quantile | 2 | 150 | 10 | 92 | 0.25% | +0.0038 | yes | 10 | 10 | 0.28% | -0.0015 | yes |
| per-step MLP | 0.05 | probability, τ 1, in-batch quantile | 0.1 | 150 | 10 | 92 | 0.38% | +0.0055 | yes | 10 | 10 | 0.03% | -0.0001 | yes |
| per-step MLP | 0.05 | probability, τ 1, in-batch quantile | 0.25 | 150 | 10 | 92 | 0.38% | +0.0055 | yes | 10 | 10 | 0.03% | -0.0001 | yes |
| per-step MLP | 0.05 | probability, τ 1, in-batch quantile | 0.5 | 150 | 10 | 92 | 0.38% | +0.0054 | yes | 10 | 10 | 0.03% | -0.0001 | yes |
| per-step MLP | 0.05 | probability, τ 1, in-batch quantile | 0.75 | 150 | 10 | 92 | 0.38% | +0.0054 | yes | 10 | 10 | 0.03% | -0.0001 | yes |
| per-step MLP | 0.05 | probability, τ 1, in-batch quantile | 1 | 150 | 10 | 92 | 0.38% | +0.0054 | yes | 10 | 10 | 0.03% | -0.0001 | yes |
| per-step MLP | 0.05 | probability, τ 1, in-batch quantile | 1.25 | 150 | 10 | 92 | 0.37% | +0.0053 | yes | 10 | 10 | 0.03% | -0.0001 | yes |
| per-step MLP | 0.05 | probability, τ 1, in-batch quantile | 1.5 | 150 | 10 | 92 | 0.37% | +0.0053 | yes | 10 | 10 | 0.03% | -0.0001 | yes |
| per-step MLP | 0.05 | probability, τ 1, in-batch quantile | 2 | 150 | 10 | 92 | 0.37% | +0.0052 | yes | 10 | 10 | 0.03% | -0.0001 | yes |
| per-step MLP | 0.1 | cross-entropy continued (control) |  | 150 | 10 | 122 | 0.18% | -0.0024 | yes | not trained | | | |  |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 0.1 | 150 | 10 | 100 | 0.01% | +0.0002 | yes | 10 | 127 | 0.94% | -0.0023 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 0.25 | 150 | 10 | 100 | 0.01% | +0.0002 | yes | 10 | 127 | 0.87% | -0.0021 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 0.5 | 150 | 10 | 100 | 0.01% | +0.0002 | yes | 10 | 127 | 0.83% | -0.0020 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 0.75 | 150 | 10 | 100 | 0.01% | +0.0002 | yes | 10 | 127 | 0.85% | -0.0021 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 1 | 150 | 10 | 96 | 0.01% | +0.0001 | yes | 10 | 127 | 0.74% | -0.0018 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 1.25 | 150 | 10 | 100 | 0.00% | -0.0000 | yes | 10 | 127 | 0.89% | -0.0022 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 1.5 | 150 | 10 | 100 | 0.01% | -0.0001 | yes | 10 | never | 1.04% | -0.0026 | **no** |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 2 | 150 | 10 | 101 | 0.05% | -0.0007 | yes | 10 | never | 1.16% | -0.0029 | **no** |
| per-step MLP | 0.1 | probability, τ 0.1, learned threshold | 0.1 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 89 | 0.48% | -0.0023 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, learned threshold | 0.25 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 89 | 0.44% | -0.0022 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, learned threshold | 0.5 | 150 | 10 | 100 | 0.01% | +0.0002 | yes | 10 | 89 | 0.42% | -0.0021 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, learned threshold | 0.75 | 150 | 10 | 100 | 0.01% | +0.0002 | yes | 10 | 89 | 0.43% | -0.0021 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, learned threshold | 1 | 150 | 10 | 100 | 0.01% | +0.0002 | yes | 10 | 89 | 0.41% | -0.0020 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, learned threshold | 1.25 | 150 | 10 | 100 | 0.02% | +0.0002 | yes | 10 | 89 | 0.38% | -0.0019 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, learned threshold | 1.5 | 150 | 10 | 100 | 0.02% | +0.0002 | yes | 10 | 89 | 0.38% | -0.0019 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, learned threshold | 2 | 150 | 10 | 101 | 0.02% | +0.0003 | yes | 10 | 89 | 0.40% | -0.0020 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 0.1 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 0.25 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 0.5 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 0.75 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 1 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 1.25 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 1.5 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 2 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.1 | 150 | 10 | 92 | 0.35% | +0.0050 | yes | 10 | 127 | 0.70% | -0.0021 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.25 | 150 | 10 | 92 | 0.37% | +0.0054 | yes | 10 | 127 | 0.87% | -0.0026 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.5 | 150 | 10 | 92 | 0.38% | +0.0058 | yes | 10 | 127 | 0.65% | -0.0020 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.75 | 150 | 10 | 92 | 0.23% | +0.0036 | yes | 10 | 127 | 0.28% | -0.0009 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 1 | 150 | 10 | 92 | 0.23% | +0.0037 | yes | 10 | 127 | 0.81% | -0.0027 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 1.25 | 150 | 10 | 91 | 0.31% | +0.0051 | yes | 10 | 95 | 0.65% | -0.0022 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 1.5 | 150 | 10 | 92 | 0.19% | +0.0031 | yes | 13 | 129 | 0.86% | -0.0029 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 2 | 150 | 10 | 88 | 0.31% | +0.0052 | yes | 11 | never | 1.18% | -0.0041 | **no** |
| per-step MLP | 0.1 | probability, τ 0.1, in-batch quantile | 0.1 | 150 | 10 | 92 | 0.36% | +0.0052 | yes | 10 | 84 | 0.37% | -0.0019 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, in-batch quantile | 0.25 | 150 | 10 | 92 | 0.35% | +0.0050 | yes | 10 | 84 | 0.26% | -0.0013 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, in-batch quantile | 0.5 | 150 | 10 | 92 | 0.34% | +0.0050 | yes | 10 | 65 | 0.40% | -0.0020 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, in-batch quantile | 0.75 | 150 | 10 | 92 | 0.32% | +0.0048 | yes | 10 | 84 | 0.37% | -0.0019 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, in-batch quantile | 1 | 150 | 10 | 92 | 0.32% | +0.0048 | yes | 10 | 31 | 0.24% | -0.0012 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, in-batch quantile | 1.25 | 150 | 10 | 92 | 0.30% | +0.0047 | yes | 10 | 10 | 0.32% | -0.0016 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, in-batch quantile | 1.5 | 150 | 10 | 92 | 0.33% | +0.0052 | yes | 10 | 10 | 0.19% | -0.0010 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, in-batch quantile | 2 | 150 | 10 | 91 | 0.27% | +0.0044 | yes | 10 | 10 | 0.31% | -0.0016 | yes |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 0.1 | 150 | 10 | 92 | 0.38% | +0.0055 | yes | 10 | 10 | 0.04% | -0.0002 | yes |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 0.25 | 150 | 10 | 92 | 0.38% | +0.0054 | yes | 10 | 10 | 0.04% | -0.0002 | yes |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 0.5 | 150 | 10 | 92 | 0.38% | +0.0054 | yes | 10 | 10 | 0.04% | -0.0002 | yes |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 0.75 | 150 | 10 | 92 | 0.37% | +0.0053 | yes | 10 | 10 | 0.04% | -0.0002 | yes |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 1 | 150 | 10 | 92 | 0.35% | +0.0050 | yes | 10 | 10 | 0.04% | -0.0002 | yes |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 1.25 | 150 | 10 | 92 | 0.37% | +0.0053 | yes | 10 | 10 | 0.04% | -0.0002 | yes |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 1.5 | 150 | 10 | 92 | 0.36% | +0.0051 | yes | 10 | 10 | 0.04% | -0.0002 | yes |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 2 | 150 | 10 | 92 | 0.37% | +0.0053 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| per-step MLP | 0.2 | cross-entropy continued (control) |  | 150 | 10 | 122 | 0.18% | -0.0024 | yes | not trained | | | |  |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 0.1 | 150 | 10 | 100 | 0.01% | +0.0002 | yes | 10 | 127 | 0.46% | -0.0007 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 0.25 | 150 | 10 | 100 | 0.01% | +0.0002 | yes | 10 | 127 | 0.48% | -0.0007 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 0.5 | 150 | 10 | 101 | 0.02% | +0.0002 | yes | 10 | 127 | 0.59% | -0.0009 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 0.75 | 150 | 10 | 101 | 0.02% | +0.0003 | yes | 10 | 127 | 0.69% | -0.0011 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 1 | 150 | 10 | 101 | 0.03% | +0.0004 | yes | 10 | 127 | 0.66% | -0.0010 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 1.25 | 150 | 10 | 101 | 0.03% | +0.0004 | yes | 10 | 127 | 0.58% | -0.0009 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 1.5 | 150 | 10 | 126 | 0.04% | +0.0006 | yes | 10 | 127 | 0.44% | -0.0007 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 2 | 150 | 10 | 127 | 0.06% | +0.0007 | yes | 11 | 127 | 0.46% | -0.0007 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, learned threshold | 0.1 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 118 | 0.42% | -0.0015 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, learned threshold | 0.25 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 118 | 0.42% | -0.0015 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, learned threshold | 0.5 | 150 | 10 | 100 | 0.01% | +0.0002 | yes | 10 | 118 | 0.45% | -0.0016 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, learned threshold | 0.75 | 150 | 10 | 100 | 0.01% | +0.0002 | yes | 10 | 118 | 0.48% | -0.0017 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, learned threshold | 1 | 150 | 10 | 101 | 0.01% | +0.0002 | yes | 10 | 118 | 0.56% | -0.0020 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, learned threshold | 1.25 | 150 | 10 | 101 | 0.01% | +0.0002 | yes | 10 | 118 | 0.53% | -0.0019 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, learned threshold | 1.5 | 150 | 10 | 101 | 0.02% | +0.0002 | yes | 10 | 108 | 0.59% | -0.0022 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, learned threshold | 2 | 150 | 10 | 101 | 0.02% | +0.0003 | yes | 10 | 118 | 0.61% | -0.0023 | yes |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 0.1 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.04% | -0.0002 | yes |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 0.25 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.04% | -0.0002 | yes |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 0.5 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.04% | -0.0002 | yes |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 0.75 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.04% | -0.0002 | yes |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 1 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 1.25 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 1.5 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 2 | 150 | 10 | 100 | 0.01% | +0.0001 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.1 | 150 | 10 | 92 | 0.40% | +0.0057 | yes | 10 | 127 | 0.43% | -0.0008 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.25 | 150 | 10 | 92 | 0.41% | +0.0059 | yes | 10 | 127 | 0.56% | -0.0011 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.5 | 150 | 10 | 92 | 0.33% | +0.0049 | yes | 10 | 127 | 0.35% | -0.0007 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.75 | 150 | 10 | 92 | 0.40% | +0.0061 | yes | 11 | 127 | 0.43% | -0.0009 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 1 | 150 | 10 | 92 | 0.36% | +0.0056 | yes | 10 | 119 | 0.80% | -0.0017 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 1.25 | 150 | 10 | 92 | 0.32% | +0.0050 | yes | 11 | 97 | 0.84% | -0.0018 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 1.5 | 150 | 10 | 91 | 0.28% | +0.0044 | yes | 10 | 112 | 0.59% | -0.0013 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 2 | 150 | 10 | 92 | 0.30% | +0.0048 | yes | 10 | 118 | 0.99% | -0.0022 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, in-batch quantile | 0.1 | 150 | 10 | 92 | 0.40% | +0.0057 | yes | 10 | 103 | 0.42% | -0.0017 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, in-batch quantile | 0.25 | 150 | 10 | 92 | 0.37% | +0.0053 | yes | 10 | 102 | 0.36% | -0.0014 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, in-batch quantile | 0.5 | 150 | 10 | 92 | 0.35% | +0.0052 | yes | 10 | 103 | 0.27% | -0.0011 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, in-batch quantile | 0.75 | 150 | 10 | 92 | 0.37% | +0.0057 | yes | 10 | 100 | 0.41% | -0.0017 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, in-batch quantile | 1 | 150 | 10 | 92 | 0.30% | +0.0048 | yes | 10 | 90 | 0.27% | -0.0011 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, in-batch quantile | 1.25 | 150 | 10 | 92 | 0.28% | +0.0045 | yes | 10 | 90 | 0.46% | -0.0019 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, in-batch quantile | 1.5 | 150 | 10 | 91 | 0.27% | +0.0043 | yes | 10 | 94 | 0.49% | -0.0021 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, in-batch quantile | 2 | 150 | 10 | 87 | 0.15% | +0.0025 | yes | 10 | 90 | 0.27% | -0.0011 | yes |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 0.1 | 150 | 10 | 92 | 0.38% | +0.0055 | yes | 10 | 10 | 0.03% | -0.0002 | yes |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 0.25 | 150 | 10 | 92 | 0.38% | +0.0055 | yes | 10 | 10 | 0.03% | -0.0002 | yes |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 0.5 | 150 | 10 | 92 | 0.39% | +0.0055 | yes | 10 | 10 | 0.03% | -0.0002 | yes |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 0.75 | 150 | 10 | 92 | 0.38% | +0.0055 | yes | 10 | 10 | 0.03% | -0.0002 | yes |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 1 | 150 | 10 | 92 | 0.39% | +0.0055 | yes | 10 | 10 | 0.03% | -0.0002 | yes |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 1.25 | 150 | 10 | 92 | 0.38% | +0.0055 | yes | 10 | 10 | 0.04% | -0.0002 | yes |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 1.5 | 150 | 10 | 92 | 0.39% | +0.0056 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 2 | 150 | 10 | 92 | 0.38% | +0.0055 | yes | 10 | 10 | 0.03% | -0.0001 | yes |
| 1-layer Transformer | 0.05 | cross-entropy continued (control) |  | 150 | 10 | 122 | 0.25% | -0.0026 | yes | not trained | | | |  |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, learned threshold | 0.1 | 150 | 10 | 128 | 0.33% | -0.0033 | yes | 12 | never | 1.45% | -0.0034 | **no** |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, learned threshold | 0.25 | 150 | 10 | 128 | 0.34% | -0.0034 | yes | 10 | never | 1.54% | -0.0036 | **no** |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, learned threshold | 0.5 | 150 | 10 | 127 | 0.36% | -0.0037 | yes | 12 | never | 1.34% | -0.0031 | **no** |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, learned threshold | 0.75 | 150 | 10 | 127 | 0.36% | -0.0037 | yes | 12 | never | 1.40% | -0.0032 | **no** |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, learned threshold | 1 | 150 | 10 | 121 | 0.35% | -0.0037 | yes | 10 | never | 1.13% | -0.0026 | **no** |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, learned threshold | 1.25 | 150 | 10 | 121 | 0.37% | -0.0040 | yes | 10 | never | 1.62% | -0.0038 | **no** |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, learned threshold | 1.5 | 150 | 10 | 120 | 0.39% | -0.0044 | yes | 10 | never | 1.59% | -0.0038 | **no** |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, learned threshold | 2 | 150 | 10 | 121 | 0.35% | -0.0043 | yes | 13 | 149 | 0.90% | -0.0022 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, learned threshold | 0.1 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 90 | 0.47% | -0.0024 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, learned threshold | 0.25 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 90 | 0.48% | -0.0025 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, learned threshold | 0.5 | 150 | 10 | 128 | 0.31% | -0.0031 | yes | 10 | 90 | 0.46% | -0.0024 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, learned threshold | 0.75 | 150 | 10 | 128 | 0.31% | -0.0031 | yes | 10 | 90 | 0.47% | -0.0024 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, learned threshold | 1 | 150 | 10 | 128 | 0.30% | -0.0030 | yes | 10 | 90 | 0.46% | -0.0024 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, learned threshold | 1.25 | 150 | 10 | 128 | 0.30% | -0.0030 | yes | 10 | 90 | 0.44% | -0.0023 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, learned threshold | 1.5 | 150 | 10 | 128 | 0.29% | -0.0029 | yes | 10 | 90 | 0.48% | -0.0025 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, learned threshold | 2 | 150 | 10 | 128 | 0.28% | -0.0029 | yes | 10 | 90 | 0.49% | -0.0026 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, learned threshold | 0.1 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, learned threshold | 0.25 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, learned threshold | 0.5 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, learned threshold | 0.75 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, learned threshold | 1 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, learned threshold | 1.25 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, learned threshold | 1.5 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, learned threshold | 2 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, in-batch quantile | 0.1 | 150 | 10 | 128 | 0.13% | +0.0015 | yes | 10 | never | 1.64% | -0.0049 | **no** |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, in-batch quantile | 0.25 | 150 | 10 | 128 | 0.06% | +0.0007 | yes | 10 | never | 1.41% | -0.0041 | **no** |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, in-batch quantile | 0.5 | 150 | 10 | 127 | 0.07% | +0.0009 | yes | 10 | never | 1.52% | -0.0047 | **no** |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, in-batch quantile | 0.75 | 150 | 10 | 96 | 0.03% | +0.0004 | yes | 15 | never | 1.42% | -0.0046 | **no** |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, in-batch quantile | 1 | 150 | 10 | 96 | 0.01% | -0.0001 | yes | 10 | never | 1.23% | -0.0042 | **no** |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, in-batch quantile | 1.25 | 150 | 10 | 96 | 0.12% | +0.0017 | yes | 10 | never | 1.18% | -0.0042 | **no** |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, in-batch quantile | 1.5 | 150 | 10 | 96 | 0.04% | +0.0006 | yes | 13 | 118 | 0.85% | -0.0031 | yes |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, in-batch quantile | 2 | 150 | 10 | 93 | 0.17% | +0.0026 | yes | 13 | never | 1.05% | -0.0040 | **no** |
| 1-layer Transformer | 0.05 | probability, τ 0.1, in-batch quantile | 0.1 | 150 | 10 | 128 | 0.16% | +0.0018 | yes | 10 | 86 | 0.44% | -0.0024 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, in-batch quantile | 0.25 | 150 | 10 | 128 | 0.14% | +0.0016 | yes | 10 | 86 | 0.43% | -0.0023 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, in-batch quantile | 0.5 | 150 | 10 | 128 | 0.18% | +0.0021 | yes | 10 | 87 | 0.49% | -0.0026 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, in-batch quantile | 0.75 | 150 | 10 | 127 | 0.10% | +0.0012 | yes | 10 | 89 | 0.32% | -0.0017 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, in-batch quantile | 1 | 150 | 10 | 127 | 0.10% | +0.0011 | yes | 10 | 89 | 0.49% | -0.0026 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, in-batch quantile | 1.25 | 150 | 10 | 97 | 0.05% | +0.0006 | yes | 10 | 89 | 0.26% | -0.0014 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, in-batch quantile | 1.5 | 150 | 10 | 121 | 0.03% | +0.0003 | yes | 10 | 89 | 0.52% | -0.0027 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, in-batch quantile | 2 | 150 | 10 | 97 | 0.14% | +0.0018 | yes | 10 | 88 | 0.45% | -0.0024 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, in-batch quantile | 0.1 | 150 | 10 | 128 | 0.17% | +0.0020 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, in-batch quantile | 0.25 | 150 | 10 | 128 | 0.16% | +0.0019 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, in-batch quantile | 0.5 | 150 | 10 | 128 | 0.16% | +0.0019 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, in-batch quantile | 0.75 | 150 | 10 | 128 | 0.16% | +0.0018 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, in-batch quantile | 1 | 150 | 10 | 128 | 0.16% | +0.0019 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, in-batch quantile | 1.25 | 150 | 10 | 128 | 0.15% | +0.0017 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, in-batch quantile | 1.5 | 150 | 10 | 128 | 0.15% | +0.0018 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, in-batch quantile | 2 | 150 | 10 | 128 | 0.15% | +0.0017 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| 1-layer Transformer | 0.1 | cross-entropy continued (control) |  | 150 | 10 | 122 | 0.25% | -0.0026 | yes | not trained | | | |  |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 0.1 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 20 | never | 1.21% | -0.0020 | **no** |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 0.25 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 20 | never | 1.25% | -0.0021 | **no** |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 0.5 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 20 | never | 1.40% | -0.0023 | **no** |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 0.75 | 150 | 10 | 128 | 0.31% | -0.0032 | yes | 20 | never | 1.08% | -0.0018 | **no** |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 1 | 150 | 10 | 128 | 0.31% | -0.0031 | yes | 20 | never | 1.32% | -0.0022 | **no** |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 1.25 | 150 | 10 | 128 | 0.30% | -0.0031 | yes | 21 | never | 1.09% | -0.0018 | **no** |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 1.5 | 150 | 10 | 128 | 0.29% | -0.0031 | yes | 21 | 129 | 0.78% | -0.0013 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 2 | 150 | 10 | 127 | 0.31% | -0.0034 | yes | 20 | 123 | 0.65% | -0.0011 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, learned threshold | 0.1 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 127 | 0.79% | -0.0033 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, learned threshold | 0.25 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 127 | 0.80% | -0.0033 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, learned threshold | 0.5 | 150 | 10 | 128 | 0.31% | -0.0031 | yes | 10 | 127 | 0.77% | -0.0032 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, learned threshold | 0.75 | 150 | 10 | 128 | 0.31% | -0.0031 | yes | 10 | 127 | 0.81% | -0.0034 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, learned threshold | 1 | 150 | 10 | 128 | 0.30% | -0.0030 | yes | 10 | 127 | 0.80% | -0.0034 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, learned threshold | 1.25 | 150 | 10 | 128 | 0.29% | -0.0029 | yes | 10 | 127 | 0.78% | -0.0033 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, learned threshold | 1.5 | 150 | 10 | 128 | 0.29% | -0.0029 | yes | 10 | 127 | 0.79% | -0.0034 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, learned threshold | 2 | 150 | 10 | 128 | 0.28% | -0.0028 | yes | 10 | 127 | 0.70% | -0.0030 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 0.1 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 10 | 0.07% | -0.0003 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 0.25 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 10 | 0.07% | -0.0003 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 0.5 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 10 | 0.07% | -0.0004 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 0.75 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 10 | 0.07% | -0.0004 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 1 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 10 | 0.07% | -0.0004 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 1.25 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 10 | 0.07% | -0.0004 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 1.5 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 10 | 0.07% | -0.0004 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 2 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 10 | 0.07% | -0.0004 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.1 | 150 | 10 | 130 | 0.18% | +0.0021 | yes | 10 | never | 1.14% | -0.0024 | **no** |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.25 | 150 | 10 | 128 | 0.21% | +0.0025 | yes | 12 | never | 1.19% | -0.0026 | **no** |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.5 | 150 | 10 | 127 | 0.12% | +0.0015 | yes | 12 | 124 | 1.00% | -0.0023 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.75 | 150 | 10 | 124 | 0.11% | +0.0015 | yes | 12 | 119 | 0.75% | -0.0019 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 1 | 150 | 10 | 97 | 0.15% | +0.0021 | yes | 10 | 122 | 0.87% | -0.0024 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 1.25 | 150 | 10 | 96 | 0.16% | +0.0024 | yes | 12 | 148 | 0.61% | -0.0017 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 1.5 | 150 | 10 | 94 | 0.14% | +0.0021 | yes | 10 | 112 | 0.24% | -0.0007 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 2 | 150 | 10 | 93 | 0.10% | +0.0015 | yes | 10 | 144 | 0.56% | -0.0017 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, in-batch quantile | 0.1 | 150 | 10 | 128 | 0.16% | +0.0019 | yes | 10 | 91 | 0.51% | -0.0023 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, in-batch quantile | 0.25 | 150 | 10 | 128 | 0.16% | +0.0019 | yes | 10 | 91 | 0.47% | -0.0021 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, in-batch quantile | 0.5 | 150 | 10 | 120 | 0.11% | +0.0014 | yes | 10 | 92 | 0.54% | -0.0025 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, in-batch quantile | 0.75 | 150 | 10 | 101 | 0.11% | +0.0014 | yes | 10 | 97 | 0.27% | -0.0013 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, in-batch quantile | 1 | 150 | 10 | 97 | 0.06% | +0.0008 | yes | 10 | 91 | 0.41% | -0.0019 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, in-batch quantile | 1.25 | 150 | 10 | 96 | 0.19% | +0.0026 | yes | 10 | 92 | 0.33% | -0.0016 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, in-batch quantile | 1.5 | 150 | 10 | 96 | 0.21% | +0.0029 | yes | 10 | 90 | 0.13% | -0.0006 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, in-batch quantile | 2 | 150 | 10 | 93 | 0.15% | +0.0023 | yes | 10 | 90 | 0.31% | -0.0015 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 0.1 | 150 | 10 | 128 | 0.17% | +0.0020 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 0.25 | 150 | 10 | 128 | 0.17% | +0.0020 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 0.5 | 150 | 10 | 128 | 0.17% | +0.0020 | yes | 10 | 10 | 0.06% | -0.0003 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 0.75 | 150 | 10 | 128 | 0.18% | +0.0021 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 1 | 150 | 10 | 130 | 0.17% | +0.0020 | yes | 10 | 10 | 0.06% | -0.0003 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 1.25 | 150 | 10 | 128 | 0.16% | +0.0019 | yes | 10 | 10 | 0.07% | -0.0003 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 1.5 | 150 | 10 | 128 | 0.20% | +0.0023 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 2 | 150 | 10 | 128 | 0.10% | +0.0011 | yes | 10 | 10 | 0.04% | -0.0002 | yes |
| 1-layer Transformer | 0.2 | cross-entropy continued (control) |  | 150 | 10 | 122 | 0.25% | -0.0026 | yes | not trained | | | |  |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 0.1 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 100 | 137 | 0.77% | -0.0008 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 0.25 | 150 | 10 | 128 | 0.31% | -0.0031 | yes | 104 | 129 | 0.87% | -0.0009 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 0.5 | 150 | 10 | 128 | 0.29% | -0.0029 | yes | 101 | 130 | 0.82% | -0.0009 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 0.75 | 150 | 10 | 128 | 0.27% | -0.0028 | yes | 100 | 130 | 0.87% | -0.0009 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 1 | 150 | 10 | 128 | 0.26% | -0.0026 | yes | 101 | 130 | 0.88% | -0.0009 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 1.25 | 150 | 10 | 129 | 0.25% | -0.0025 | yes | 101 | 130 | 0.89% | -0.0010 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 1.5 | 150 | 10 | 129 | 0.24% | -0.0024 | yes | 103 | 130 | 0.81% | -0.0009 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 2 | 150 | 10 | 129 | 0.21% | -0.0022 | yes | 21 | 133 | 0.78% | -0.0008 | yes |
| 1-layer Transformer | 0.2 | probability, τ 0.1, learned threshold | 0.1 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | never | 1.31% | -0.0030 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 0.1, learned threshold | 0.25 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | never | 1.25% | -0.0029 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 0.1, learned threshold | 0.5 | 150 | 10 | 128 | 0.31% | -0.0031 | yes | 10 | never | 1.25% | -0.0029 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 0.1, learned threshold | 0.75 | 150 | 10 | 128 | 0.30% | -0.0030 | yes | 10 | never | 1.48% | -0.0035 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 0.1, learned threshold | 1 | 150 | 10 | 128 | 0.29% | -0.0029 | yes | 10 | never | 1.36% | -0.0032 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 0.1, learned threshold | 1.25 | 150 | 10 | 128 | 0.28% | -0.0028 | yes | 10 | never | 1.39% | -0.0033 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 0.1, learned threshold | 1.5 | 150 | 10 | 128 | 0.27% | -0.0027 | yes | 10 | never | 1.35% | -0.0032 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 0.1, learned threshold | 2 | 150 | 10 | 128 | 0.26% | -0.0026 | yes | 10 | never | 1.22% | -0.0029 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 0.1 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 84 | 0.13% | -0.0006 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 0.25 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 84 | 0.13% | -0.0006 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 0.5 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 84 | 0.12% | -0.0006 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 0.75 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 84 | 0.12% | -0.0006 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 1 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 84 | 0.12% | -0.0006 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 1.25 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 84 | 0.12% | -0.0006 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 1.5 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 84 | 0.12% | -0.0006 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 2 | 150 | 10 | 128 | 0.32% | -0.0032 | yes | 10 | 84 | 0.12% | -0.0006 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.1 | 150 | 10 | 130 | 0.16% | +0.0019 | yes | 11 | never | 1.11% | -0.0015 | **no** |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.25 | 150 | 10 | 130 | 0.15% | +0.0017 | yes | 11 | 127 | 0.87% | -0.0012 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.5 | 150 | 10 | 128 | 0.15% | +0.0018 | yes | 15 | 127 | 0.81% | -0.0011 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.75 | 150 | 10 | 128 | 0.25% | +0.0032 | yes | 19 | 122 | 0.96% | -0.0014 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 1 | 150 | 10 | 127 | 0.17% | +0.0023 | yes | 15 | 122 | 0.78% | -0.0012 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 1.25 | 150 | 10 | 123 | 0.33% | +0.0045 | yes | 15 | 119 | 0.68% | -0.0011 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 1.5 | 150 | 10 | 96 | 0.14% | +0.0020 | yes | 15 | 122 | 0.71% | -0.0012 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 2 | 150 | 10 | 93 | 0.30% | +0.0045 | yes | 12 | 113 | 0.82% | -0.0015 | yes |
| 1-layer Transformer | 0.2 | probability, τ 0.1, in-batch quantile | 0.1 | 150 | 10 | 128 | 0.11% | +0.0012 | yes | 11 | 148 | 0.90% | -0.0027 | yes |
| 1-layer Transformer | 0.2 | probability, τ 0.1, in-batch quantile | 0.25 | 150 | 10 | 128 | 0.21% | +0.0025 | yes | 11 | 149 | 0.85% | -0.0026 | yes |
| 1-layer Transformer | 0.2 | probability, τ 0.1, in-batch quantile | 0.5 | 150 | 10 | 120 | 0.10% | +0.0013 | yes | 10 | 126 | 0.65% | -0.0021 | yes |
| 1-layer Transformer | 0.2 | probability, τ 0.1, in-batch quantile | 0.75 | 150 | 10 | 97 | 0.13% | +0.0018 | yes | 11 | 147 | 0.94% | -0.0032 | yes |
| 1-layer Transformer | 0.2 | probability, τ 0.1, in-batch quantile | 1 | 150 | 10 | 96 | 0.13% | +0.0018 | yes | 11 | 111 | 0.72% | -0.0026 | yes |
| 1-layer Transformer | 0.2 | probability, τ 0.1, in-batch quantile | 1.25 | 150 | 10 | 96 | 0.29% | +0.0042 | yes | 10 | 112 | 0.58% | -0.0021 | yes |
| 1-layer Transformer | 0.2 | probability, τ 0.1, in-batch quantile | 1.5 | 150 | 10 | 93 | 0.14% | +0.0021 | yes | 11 | 106 | 0.46% | -0.0017 | yes |
| 1-layer Transformer | 0.2 | probability, τ 0.1, in-batch quantile | 2 | 150 | 10 | 96 | 0.25% | +0.0040 | yes | 11 | 107 | 0.80% | -0.0030 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 0.1 | 150 | 10 | 128 | 0.16% | +0.0019 | yes | 10 | 10 | 0.10% | -0.0005 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 0.25 | 150 | 10 | 128 | 0.17% | +0.0019 | yes | 10 | 10 | 0.11% | -0.0005 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 0.5 | 150 | 10 | 128 | 0.15% | +0.0018 | yes | 10 | 10 | 0.11% | -0.0005 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 0.75 | 150 | 10 | 128 | 0.16% | +0.0019 | yes | 10 | 10 | 0.10% | -0.0005 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 1 | 150 | 10 | 128 | 0.13% | +0.0015 | yes | 10 | 10 | 0.07% | -0.0003 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 1.25 | 150 | 10 | 130 | 0.18% | +0.0022 | yes | 10 | 10 | 0.13% | -0.0006 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 1.5 | 150 | 10 | 128 | 0.09% | +0.0010 | yes | 10 | 10 | 0.11% | -0.0005 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 2 | 150 | 10 | 130 | 0.12% | +0.0015 | yes | 10 | 10 | 0.07% | -0.0003 | yes |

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
- `plots/curves/mlp_learned_prob_tau0.1.png`
- `plots/curves/mlp_learned_prob_tau1.png`
- `plots/curves/mlp_inbatch_logprob_tau0.5.png`
- `plots/curves/mlp_inbatch_prob_tau0.1.png`
- `plots/curves/mlp_inbatch_prob_tau1.png`
- `plots/curves/transformer_learned_logprob_tau0.5.png`
- `plots/curves/transformer_learned_prob_tau0.1.png`
- `plots/curves/transformer_learned_prob_tau1.png`
- `plots/curves/transformer_inbatch_logprob_tau0.5.png`
- `plots/curves/transformer_inbatch_prob_tau0.1.png`
- `plots/curves/transformer_inbatch_prob_tau1.png`
