# cp_size_long_selected on PRM800K: 300-epoch set-size stage of selected configurations

Every run starts from the epoch of lowest validation cross-entropy of the cross-entropy run of the same scorer (cp_ce_converged, the start of cp_size_weight_grid/from_best) and trains for 12 epochs (cp_size_weight_grid: 150) with a fresh AdamW state (2 warm-up epochs), step decay ×0.1 after epochs 6, 9, seed 0, batch 8, on all training traces. Everything else is that of the 150-epoch runs. 24 fine-tunes, one per configuration already selected in cp_size_weight_grid (scorer, threshold method, loss, α, weight), and one control (cross-entropy continued) per scorer and α. Epochs count from 1 from the start of the fine-tune. Test: threshold calibrated on the calibration split, evaluated on the test split.

**Selection** (as in cp_size_weight_grid). A fine-tune's selected epoch has the lowest validation soft set size of its own loss at the two-fold calibrated validation threshold at its α; the control's has the lowest validation cross-entropy, and the control at each loss's lowest validation soft size is the like-for-like control. *150* is the run of cp_size_weight_grid/from_best with the same configuration, at its own selected and last epochs; *300* this run. Differences are test relative set size minus that of the comparison (negative: smaller sets).

**Intervals.** Bootstrap over problems: 200 resamples of the 3 test problems (9 traces), threshold calibrated once on the whole calibration split; seed fixed, the same resamples for every checkpoint (paired). Coverage intervals are 95% percentile intervals; differences (300 − 150, and against the controls) are paired on the same resampled problems. Differences against the baseline have no interval. 150-epoch counterparts found: 7 of 30 (`assets/experiments/c006_conformal_training_prm800k/cp_size_weight_grid/smoke/from_best`).

## α = 0.05 (target coverage 0.95), per-step MLP, qwen3_5_9b

Cross-entropy baseline (the start of every run, cp_ce_converged): at its epoch of lowest validation cross-entropy (4), validation relative set size 1.000, test relative set size 1.000, test coverage 1.000 [1.000, 1.000]; at its last epoch (12), test relative set size 1.000, test coverage 1.000 [1.000, 1.000].

| Run | Weight | Epoch, 150 / 300 | Val rel. size, 150 / 300 | Test rel. size, 150 | Test rel. size, 300 | 300 − 150 [95% CI] | 300 vs control [95% CI] | 300 vs like-for-like control [95% CI] | 300 vs baseline | Test coverage, 150 [95% CI] | Test coverage, 300 [95% CI] | Last epoch: test rel. size, 150 | Last epoch: test rel. size, 300 | Last epoch: 300 − 150 [95% CI] | Last epoch: test coverage, 150 [95% CI] | Last epoch: test coverage, 300 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy continued (control), lowest validation cross-entropy |  | – / 3 | – / 1.000 |  | 1.000 |  |  |  | +0.000 |  | 1.000 [1.000, 1.000] |  | 1.000 |  |  | 1.000 [1.000, 1.000] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 |  | – / 12 | – / 1.000 |  | 1.000 |  |  |  | +0.000 |  | 1.000 [1.000, 1.000] |  |  |  |  |  |
| control at the epoch of lowest validation soft size, probability, τ 0.1 |  | – / 1 | – / 1.000 |  | 1.000 |  |  |  | +0.000 |  | 1.000 [1.000, 1.000] |  |  |  |  |  |
| in-batch quantile, log-probability, τ 0.5 | 1.25 | – / 12 | – / 1.000 |  | 1.000 |  | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 |  | 1.000 [1.000, 1.000] |  | 1.000 |  |  | 1.000 [1.000, 1.000] |
| in-batch quantile, probability, τ 0.1 | 2 | – / 1 | – / 1.000 |  | 1.000 |  | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 |  | 1.000 [1.000, 1.000] |  | 1.000 |  |  | 1.000 [1.000, 1.000] |
| learned threshold, log-probability, τ 0.5 | 0.5 | – / 12 | – / 1.000 |  | 1.000 |  | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 |  | 1.000 [1.000, 1.000] |  | 1.000 |  |  | 1.000 [1.000, 1.000] |
| learned threshold, probability, τ 0.1 | 0.1 | – / 1 | – / 1.000 |  | 1.000 |  | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 |  | 1.000 [1.000, 1.000] |  | 1.000 |  |  | 1.000 [1.000, 1.000] |

## α = 0.05 (target coverage 0.95), 1-layer Transformer, qwen3_5_9b

Cross-entropy baseline (the start of every run, cp_ce_converged): at its epoch of lowest validation cross-entropy (2), validation relative set size 1.000, test relative set size 1.000, test coverage 1.000 [1.000, 1.000]; at its last epoch (12), test relative set size 1.000, test coverage 1.000 [1.000, 1.000].

| Run | Weight | Epoch, 150 / 300 | Val rel. size, 150 / 300 | Test rel. size, 150 | Test rel. size, 300 | 300 − 150 [95% CI] | 300 vs control [95% CI] | 300 vs like-for-like control [95% CI] | 300 vs baseline | Test coverage, 150 [95% CI] | Test coverage, 300 [95% CI] | Last epoch: test rel. size, 150 | Last epoch: test rel. size, 300 | Last epoch: 300 − 150 [95% CI] | Last epoch: test coverage, 150 [95% CI] | Last epoch: test coverage, 300 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy continued (control), lowest validation cross-entropy |  | – / 9 | – / 1.000 |  | 1.000 |  |  |  | +0.000 |  | 1.000 [1.000, 1.000] |  | 1.000 |  |  | 1.000 [1.000, 1.000] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 |  | – / 1 | – / 1.000 |  | 1.000 |  |  |  | +0.000 |  | 1.000 [1.000, 1.000] |  |  |  |  |  |
| control at the epoch of lowest validation soft size, probability, τ 0.1 |  | – / 1 | – / 1.000 |  | 1.000 |  |  |  | +0.000 |  | 1.000 [1.000, 1.000] |  |  |  |  |  |
| control at the epoch of lowest validation soft size, probability, τ 1 |  | – / 1 | – / 1.000 |  | 1.000 |  |  |  | +0.000 |  | 1.000 [1.000, 1.000] |  |  |  |  |  |
| in-batch quantile, log-probability, τ 0.5 | 2 | – / 1 | – / 1.000 |  | 1.000 |  | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 |  | 1.000 [1.000, 1.000] |  | 1.000 |  |  | 1.000 [1.000, 1.000] |
| in-batch quantile, probability, τ 0.1 | 0.1 | – / 1 | – / 1.000 |  | 1.000 |  | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 |  | 1.000 [1.000, 1.000] |  | 1.000 |  |  | 1.000 [1.000, 1.000] |
| learned threshold, log-probability, τ 0.5 | 1 | – / 1 | – / 1.000 |  | 1.000 |  | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 |  | 1.000 [1.000, 1.000] |  | 1.000 |  |  | 1.000 [1.000, 1.000] |
| learned threshold, probability, τ 1 | 0.1 | – / 1 | – / 1.000 |  | 1.000 |  | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 |  | 1.000 [1.000, 1.000] |  | 1.000 |  |  | 1.000 [1.000, 1.000] |

## α = 0.1 (target coverage 0.9), per-step MLP, qwen3_5_9b

Cross-entropy baseline (the start of every run, cp_ce_converged): at its epoch of lowest validation cross-entropy (4), validation relative set size 1.000, test relative set size 0.636, test coverage 1.000 [1.000, 1.000]; at its last epoch (12), test relative set size 0.922, test coverage 1.000 [1.000, 1.000].

| Run | Weight | Epoch, 150 / 300 | Val rel. size, 150 / 300 | Test rel. size, 150 | Test rel. size, 300 | 300 − 150 [95% CI] | 300 vs control [95% CI] | 300 vs like-for-like control [95% CI] | 300 vs baseline | Test coverage, 150 [95% CI] | Test coverage, 300 [95% CI] | Last epoch: test rel. size, 150 | Last epoch: test rel. size, 300 | Last epoch: 300 − 150 [95% CI] | Last epoch: test coverage, 150 [95% CI] | Last epoch: test coverage, 300 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy continued (control), lowest validation cross-entropy |  | 1 / 3 | 1.000 / 1.000 | 0.588 | 0.636 | +0.048 [+0.000, +0.081] |  |  | +0.000 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.992 | 0.599 | -0.394 [-0.473, -0.274] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 |  | 12 / 12 | 1.000 / 1.000 | 0.992 | 0.599 | -0.394 [-0.473, -0.274] |  |  | -0.038 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |  |  |  |  |  |
| control at the epoch of lowest validation soft size, probability, τ 0.1 |  | – / 1 | – / 1.000 |  | 0.636 |  |  |  | +0.000 |  | 1.000 [1.000, 1.000] |  |  |  |  |  |
| in-batch quantile, log-probability, τ 0.5 | 0.5 | 12 / 12 | 1.000 / 1.000 | 1.000 | 0.655 | -0.345 [-0.429, -0.216] | +0.019 [+0.000, +0.033] | +0.057 [+0.000, +0.067] | +0.019 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 | 0.655 | -0.345 [-0.429, -0.216] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| in-batch quantile, probability, τ 0.1 | 0.5 | – / 1 | – / 1.000 |  | 0.648 |  | +0.011 [+0.000, +0.033] | +0.011 [+0.000, +0.033] | +0.011 |  | 1.000 [1.000, 1.000] |  | 0.655 |  |  | 1.000 [1.000, 1.000] |
| learned threshold, log-probability, τ 0.5 | 2 | 12 / 12 | 1.000 / 1.000 | 0.955 | 0.704 | -0.251 [-0.322, +0.000] | +0.067 [+0.033, +0.087] | +0.105 [+0.057, +0.141] | +0.067 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.955 | 0.704 | -0.251 [-0.322, +0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| learned threshold, probability, τ 0.1 | 0.75 | – / 1 | – / 1.000 |  | 0.636 |  | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 |  | 1.000 [1.000, 1.000] |  | 0.655 |  |  | 1.000 [1.000, 1.000] |

## α = 0.1 (target coverage 0.9), 1-layer Transformer, qwen3_5_9b

Cross-entropy baseline (the start of every run, cp_ce_converged): at its epoch of lowest validation cross-entropy (2), validation relative set size 1.000, test relative set size 0.722, test coverage 1.000 [1.000, 1.000]; at its last epoch (12), test relative set size 0.941, test coverage 1.000 [1.000, 1.000].

| Run | Weight | Epoch, 150 / 300 | Val rel. size, 150 / 300 | Test rel. size, 150 | Test rel. size, 300 | 300 − 150 [95% CI] | 300 vs control [95% CI] | 300 vs like-for-like control [95% CI] | 300 vs baseline | Test coverage, 150 [95% CI] | Test coverage, 300 [95% CI] | Last epoch: test rel. size, 150 | Last epoch: test rel. size, 300 | Last epoch: 300 − 150 [95% CI] | Last epoch: test coverage, 150 [95% CI] | Last epoch: test coverage, 300 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy continued (control), lowest validation cross-entropy |  | 1 / 9 | 1.000 / 1.000 | 0.856 | 0.928 | +0.071 [+0.030, +0.095] |  |  | +0.205 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.966 | 0.928 | -0.039 [-0.073, +0.030] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 |  | 12 / 1 | 1.000 / 1.000 | 0.966 | 0.763 | -0.203 [-0.214, -0.196] |  |  | +0.041 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |  |  |  |  |  |
| control at the epoch of lowest validation soft size, probability, τ 0.1 |  | – / 1 | – / 1.000 |  | 0.763 |  |  |  | +0.041 |  | 1.000 [1.000, 1.000] |  |  |  |  |  |
| control at the epoch of lowest validation soft size, probability, τ 1 |  | 1 / 1 | 1.000 / 1.000 | 0.856 | 0.763 | -0.094 [-0.196, -0.037] |  |  | +0.041 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |  |  |  |  |  |
| in-batch quantile, log-probability, τ 0.5 | 0.25 | – / 1 | – / 1.000 |  | 0.770 |  | -0.158 [-0.256, -0.102] | +0.007 [-0.030, +0.030] | +0.047 |  | 1.000 [1.000, 1.000] |  | 0.848 |  |  | 1.000 [1.000, 1.000] |
| in-batch quantile, probability, τ 0.1 | 0.1 | – / 1 | – / 1.000 |  | 0.770 |  | -0.158 [-0.256, -0.102] | +0.007 [-0.030, +0.030] | +0.047 |  | 1.000 [1.000, 1.000] |  | 0.848 |  |  | 1.000 [1.000, 1.000] |
| learned threshold, log-probability, τ 0.5 | 1.5 | – / 1 | – / 1.000 |  | 0.753 |  | -0.175 [-0.256, -0.132] | -0.010 [-0.030, +0.000] | +0.030 |  | 1.000 [1.000, 1.000] |  | 0.878 |  |  | 1.000 [1.000, 1.000] |
| learned threshold, probability, τ 1 | 0.1 | – / 1 | – / 1.000 |  | 0.753 |  | -0.175 [-0.256, -0.132] | -0.010 [-0.030, +0.000] | +0.030 |  | 1.000 [1.000, 1.000] |  | 0.869 |  |  | 1.000 [1.000, 1.000] |

## α = 0.2 (target coverage 0.8), per-step MLP, qwen3_5_9b

Cross-entropy baseline (the start of every run, cp_ce_converged): at its epoch of lowest validation cross-entropy (4), validation relative set size 0.622, test relative set size 0.547, test coverage 1.000 [1.000, 1.000]; at its last epoch (12), test relative set size 0.695, test coverage 0.889 [0.667, 1.000].

| Run | Weight | Epoch, 150 / 300 | Val rel. size, 150 / 300 | Test rel. size, 150 | Test rel. size, 300 | 300 − 150 [95% CI] | 300 vs control [95% CI] | 300 vs like-for-like control [95% CI] | 300 vs baseline | Test coverage, 150 [95% CI] | Test coverage, 300 [95% CI] | Last epoch: test rel. size, 150 | Last epoch: test rel. size, 300 | Last epoch: 300 − 150 [95% CI] | Last epoch: test coverage, 150 [95% CI] | Last epoch: test coverage, 300 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy continued (control), lowest validation cross-entropy |  | 1 / 3 | 0.649 / 0.607 | 0.538 | 0.547 | +0.009 [+0.000, +0.015] |  |  | +0.000 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.437 | 0.488 | +0.051 [+0.034, +0.143] | 0.778 [0.000, 1.000] | 0.889 [0.667, 1.000] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 |  | 1 / 1 | 0.649 / 0.622 | 0.538 | 0.547 | +0.009 [+0.000, +0.015] |  |  | +0.000 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |  |  |  |  |  |
| control at the epoch of lowest validation soft size, probability, τ 0.1 |  | – / 1 | – / 0.622 |  | 0.547 |  |  |  | +0.000 |  | 1.000 [1.000, 1.000] |  |  |  |  |  |
| in-batch quantile, log-probability, τ 0.5 | 1.5 | – / 3 | – / 0.590 |  | 0.547 |  | +0.001 [-0.024, +0.015] | +0.001 [-0.024, +0.015] | +0.001 |  | 1.000 [1.000, 1.000] |  | 0.505 |  |  | 0.889 [0.667, 1.000] |
| in-batch quantile, probability, τ 0.1 | 0.5 | – / 2 | – / 0.616 |  | 0.556 |  | +0.009 [-0.024, +0.031] | +0.009 [-0.024, +0.031] | +0.009 |  | 1.000 [1.000, 1.000] |  | 0.498 |  |  | 0.889 [0.667, 1.000] |
| learned threshold, log-probability, τ 0.5 | 1 | – / 2 | – / 0.620 |  | 0.547 |  | +0.001 [-0.024, +0.015] | +0.001 [-0.024, +0.015] | +0.001 |  | 1.000 [1.000, 1.000] |  | 0.511 |  |  | 1.000 [1.000, 1.000] |
| learned threshold, probability, τ 0.1 | 2 | – / 1 | – / 0.622 |  | 0.547 |  | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 |  | 1.000 [1.000, 1.000] |  | 0.511 |  |  | 1.000 [1.000, 1.000] |

## α = 0.2 (target coverage 0.8), 1-layer Transformer, qwen3_5_9b

Cross-entropy baseline (the start of every run, cp_ce_converged): at its epoch of lowest validation cross-entropy (2), validation relative set size 0.729, test relative set size 0.664, test coverage 1.000 [1.000, 1.000]; at its last epoch (12), test relative set size 0.811, test coverage 1.000 [1.000, 1.000].

| Run | Weight | Epoch, 150 / 300 | Val rel. size, 150 / 300 | Test rel. size, 150 | Test rel. size, 300 | 300 − 150 [95% CI] | 300 vs control [95% CI] | 300 vs like-for-like control [95% CI] | 300 vs baseline | Test coverage, 150 [95% CI] | Test coverage, 300 [95% CI] | Last epoch: test rel. size, 150 | Last epoch: test rel. size, 300 | Last epoch: 300 − 150 [95% CI] | Last epoch: test coverage, 150 [95% CI] | Last epoch: test coverage, 300 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy continued (control), lowest validation cross-entropy |  | 1 / 9 | 0.708 / 0.691 | 0.791 | 0.880 | +0.089 [+0.000, +0.145] |  |  | +0.215 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.723 | 0.880 | +0.157 [+0.093, +0.243] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 |  | 2 / 11 | 0.705 / 0.691 | 0.894 | 0.880 | -0.014 [-0.045, +0.033] |  |  | +0.215 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |  |  |  |  |  |
| control at the epoch of lowest validation soft size, probability, τ 0.1 |  | – / 11 | – / 0.691 |  | 0.880 |  |  |  | +0.215 |  | 1.000 [1.000, 1.000] |  |  |  |  |  |
| control at the epoch of lowest validation soft size, probability, τ 1 |  | 1 / 6 | 0.708 / 0.693 | 0.791 | 0.880 | +0.089 [+0.000, +0.145] |  |  | +0.215 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |  |  |  |  |  |
| in-batch quantile, log-probability, τ 0.5 | 0.1 | – / 12 | – / 0.717 |  | 0.631 |  | -0.248 [-0.309, -0.071] | -0.248 [-0.309, -0.071] | -0.033 |  | 1.000 [1.000, 1.000] |  | 0.631 |  |  | 1.000 [1.000, 1.000] |
| in-batch quantile, probability, τ 1 | 0.5 | 2 / 12 | 0.741 / 0.717 | 0.771 | 0.642 | -0.130 [-0.158, +0.000] | -0.238 [-0.309, -0.071] | -0.238 [-0.309, -0.071] | -0.023 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.656 | 0.642 | -0.014 [-0.031, +0.010] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| learned threshold, log-probability, τ 0.5 | 1.5 | – / 12 | – / 0.696 |  | 0.747 |  | -0.132 [-0.175, -0.071] | -0.132 [-0.175, -0.071] | +0.083 |  | 1.000 [1.000, 1.000] |  | 0.747 |  |  | 1.000 [1.000, 1.000] |
| learned threshold, probability, τ 0.1 | 2 | – / 12 | – / 0.696 |  | 0.747 |  | -0.132 [-0.175, -0.071] | -0.132 [-0.175, -0.071] | +0.083 |  | 1.000 [1.000, 1.000] |  | 0.747 |  |  | 1.000 [1.000, 1.000] |

## Convergence

29 of 30 runs have a training loss that does not meet the 1% rule (relative change of the mean of the last 10% of epochs against the 10% before); the absolute change is given beside it, since a loss near zero can fail the relative rule on noise alone. The last column gives the same flag for the 150-epoch counterpart.

| Scorer | α | Run | Weight | Epochs | Cls: first N | Cls: stays from N | Cls: rel. change, last 10% | Cls: abs. change, last 10% | Cls: converged (1% rule) | Size: first N | Size: stays from N | Size: rel. change, last 10% | Size: abs. change, last 10% | Size: converged (1% rule) | 150-epoch run converged (cls / size) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 0.05 | cross-entropy continued (control) |  | 12 | never | never | 1.67% | +0.0257 | **no** | not trained | | | |  |  |
| per-step MLP | 0.05 | in-batch quantile, probability, τ 0.1 | 2 | 12 | never | never | 8.87% | +0.1428 | **no** | never | never | 2.08% | +0.0091 | **no** |  |
| per-step MLP | 0.05 | in-batch quantile, log-probability, τ 0.5 | 1.25 | 12 | never | never | 9.23% | +0.1471 | **no** | never | never | 12.14% | +0.0324 | **no** |  |
| per-step MLP | 0.05 | learned threshold, probability, τ 0.1 | 0.1 | 12 | 12 | 12 | 0.49% | +0.0082 | yes | 10 | never | 3.11% | -0.0160 | **no** |  |
| per-step MLP | 0.05 | learned threshold, log-probability, τ 0.5 | 0.5 | 12 | 12 | 12 | 0.63% | +0.0104 | yes | 10 | never | 8.54% | -0.0356 | **no** |  |
| per-step MLP | 0.1 | cross-entropy continued (control) |  | 12 | never | never | 1.67% | +0.0257 | **no** | not trained | | | |  | no / – |
| per-step MLP | 0.1 | in-batch quantile, probability, τ 0.1 | 0.5 | 12 | never | never | 8.99% | +0.1444 | **no** | never | never | 3.00% | +0.0129 | **no** |  |
| per-step MLP | 0.1 | in-batch quantile, log-probability, τ 0.5 | 0.5 | 12 | never | never | 9.14% | +0.1462 | **no** | never | never | 11.38% | +0.0303 | **no** | no / no |
| per-step MLP | 0.1 | learned threshold, probability, τ 0.1 | 0.75 | 12 | 12 | 12 | 0.56% | +0.0094 | yes | 12 | 12 | 0.97% | -0.0044 | yes |  |
| per-step MLP | 0.1 | learned threshold, log-probability, τ 0.5 | 2 | 12 | never | never | 1.02% | +0.0172 | **no** | never | never | 13.70% | +0.0389 | **no** | no / no |
| per-step MLP | 0.2 | cross-entropy continued (control) |  | 12 | never | never | 1.67% | +0.0257 | **no** | not trained | | | |  | no / – |
| per-step MLP | 0.2 | in-batch quantile, probability, τ 0.1 | 0.5 | 12 | never | never | 8.99% | +0.1444 | **no** | never | never | 3.00% | +0.0129 | **no** |  |
| per-step MLP | 0.2 | in-batch quantile, log-probability, τ 0.5 | 1.5 | 12 | never | never | 9.27% | +0.1478 | **no** | never | never | 12.32% | +0.0330 | **no** |  |
| per-step MLP | 0.2 | learned threshold, probability, τ 0.1 | 2 | 12 | 12 | 12 | 0.67% | +0.0113 | yes | never | never | 12.25% | +0.0435 | **no** |  |
| per-step MLP | 0.2 | learned threshold, log-probability, τ 0.5 | 1 | 12 | 12 | 12 | 0.75% | +0.0125 | yes | 10 | never | 21.78% | +0.0417 | **no** |  |
| 1-layer Transformer | 0.05 | cross-entropy continued (control) |  | 12 | never | never | 12.21% | -0.0572 | **no** | not trained | | | |  |  |
| 1-layer Transformer | 0.05 | in-batch quantile, probability, τ 0.1 | 0.1 | 12 | 10 | never | 1.71% | -0.0107 | **no** | never | never | 18.17% | -0.0163 | **no** |  |
| 1-layer Transformer | 0.05 | in-batch quantile, log-probability, τ 0.5 | 2 | 12 | never | never | 4.79% | +0.0250 | **no** | never | never | 13.06% | -0.0081 | **no** |  |
| 1-layer Transformer | 0.05 | learned threshold, probability, τ 1 | 0.1 | 12 | never | never | 1.24% | +0.0064 | **no** | 10 | 10 | 0.46% | -0.0021 | yes |  |
| 1-layer Transformer | 0.05 | learned threshold, log-probability, τ 0.5 | 1 | 12 | never | never | 1.45% | +0.0075 | **no** | never | never | 5.01% | -0.0042 | **no** |  |
| 1-layer Transformer | 0.1 | cross-entropy continued (control) |  | 12 | never | never | 12.21% | -0.0572 | **no** | not trained | | | |  | no / – |
| 1-layer Transformer | 0.1 | in-batch quantile, probability, τ 0.1 | 0.1 | 12 | 10 | never | 1.71% | -0.0107 | **no** | never | never | 18.17% | -0.0163 | **no** |  |
| 1-layer Transformer | 0.1 | in-batch quantile, log-probability, τ 0.5 | 0.25 | 12 | 10 | never | 1.63% | -0.0100 | **no** | never | never | 11.34% | -0.0070 | **no** |  |
| 1-layer Transformer | 0.1 | learned threshold, probability, τ 1 | 0.1 | 12 | never | never | 1.24% | +0.0064 | **no** | 11 | 11 | 0.89% | -0.0039 | yes |  |
| 1-layer Transformer | 0.1 | learned threshold, log-probability, τ 0.5 | 1.5 | 12 | never | never | 1.57% | +0.0081 | **no** | never | never | 5.30% | -0.0037 | **no** |  |
| 1-layer Transformer | 0.2 | cross-entropy continued (control) |  | 12 | never | never | 12.21% | -0.0572 | **no** | not trained | | | |  | no / – |
| 1-layer Transformer | 0.2 | in-batch quantile, probability, τ 1 | 0.5 | 12 | 10 | never | 1.25% | -0.0078 | **no** | never | never | 1.78% | -0.0074 | **no** | no / yes |
| 1-layer Transformer | 0.2 | in-batch quantile, log-probability, τ 0.5 | 0.1 | 12 | 10 | never | 2.17% | -0.0137 | **no** | never | never | 10.93% | -0.0067 | **no** |  |
| 1-layer Transformer | 0.2 | learned threshold, probability, τ 0.1 | 2 | 12 | never | never | 2.19% | +0.0113 | **no** | never | never | 1.07% | -0.0009 | **no** |  |
| 1-layer Transformer | 0.2 | learned threshold, log-probability, τ 0.5 | 1.5 | 12 | never | never | 1.61% | +0.0083 | **no** | never | never | 3.47% | -0.0020 | **no** |  |

## Figures

- `plots/compare_test_size_selected.png`
- `plots/compare_test_size_last.png`
- `plots/compare_coverage_selected.png`
- `plots/compare_coverage_last.png`
- `plots/curves/mlp_a0.05.png`
- `plots/curves/mlp_a0.1.png`
- `plots/curves/mlp_a0.2.png`
- `plots/curves/transformer_a0.05.png`
- `plots/curves/transformer_a0.1.png`
- `plots/curves/transformer_a0.2.png`
