# cp_size_long_selected on PRM800K: 300-epoch set-size stage of selected configurations

Every run starts from the epoch of lowest validation cross-entropy of the cross-entropy run of the same scorer (cp_ce_converged, the start of cp_size_weight_grid/from_best) and trains for 300 epochs (cp_size_weight_grid: 150) with a fresh AdamW state (2 warm-up epochs), step decay ×0.1 after epochs 150, 225, seed 0, batch 256, on all training traces. Everything else is that of the 150-epoch runs. 24 fine-tunes, one per configuration already selected in cp_size_weight_grid (scorer, threshold method, loss, α, weight), and one control (cross-entropy continued) per scorer and α. Epochs count from 1 from the start of the fine-tune. Test: threshold calibrated on the calibration split, evaluated on the test split.

**Selection** (as in cp_size_weight_grid). A fine-tune's selected epoch has the lowest validation soft set size of its own loss at the two-fold calibrated validation threshold at its α; the control's has the lowest validation cross-entropy, and the control at each loss's lowest validation soft size is the like-for-like control. *150* is the run of cp_size_weight_grid/from_best with the same configuration, at its own selected and last epochs; *300* this run. Differences are test relative set size minus that of the comparison (negative: smaller sets).

**Intervals.** Bootstrap over problems: 1000 resamples of the 1000 test problems (5356 traces), threshold calibrated once on the whole calibration split; seed fixed, the same resamples for every checkpoint (paired). Coverage intervals are 95% percentile intervals; differences (300 − 150, and against the controls) are paired on the same resampled problems. Differences against the baseline have no interval. 150-epoch counterparts found: 30 of 30 (`assets/experiments/c006_conformal_training_prm800k/cp_size_weight_grid/from_best`).

## α = 0.05 (target coverage 0.95), per-step MLP, qwen3_5_9b

Cross-entropy baseline (the start of every run, cp_ce_converged): at its epoch of lowest validation cross-entropy (14), validation relative set size 0.537, test relative set size 0.537, test coverage 0.948 [0.942, 0.954]; at its last epoch (500), test relative set size 0.633, test coverage 0.951 [0.945, 0.957].

| Run | Weight | Epoch, 150 / 300 | Val rel. size, 150 / 300 | Test rel. size, 150 | Test rel. size, 300 | 300 − 150 [95% CI] | 300 vs control [95% CI] | 300 vs like-for-like control [95% CI] | 300 vs baseline | Test coverage, 150 [95% CI] | Test coverage, 300 [95% CI] | Last epoch: test rel. size, 150 | Last epoch: test rel. size, 300 | Last epoch: 300 − 150 [95% CI] | Last epoch: test coverage, 150 [95% CI] | Last epoch: test coverage, 300 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy continued (control), lowest validation cross-entropy |  | 1 / 1 | 0.542 / 0.542 | 0.530 | 0.530 | +0.000 [+0.000, +0.000] |  |  | -0.006 | 0.947 [0.941, 0.953] | 0.947 [0.941, 0.953] | 0.568 | 0.625 | +0.057 [+0.053, +0.061] | 0.949 [0.943, 0.955] | 0.954 [0.948, 0.960] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 |  | 17 / 17 | 0.532 / 0.532 | 0.533 | 0.533 | +0.000 [+0.000, +0.000] |  |  | -0.004 | 0.948 [0.942, 0.954] | 0.948 [0.942, 0.954] |  |  |  |  |  |
| control at the epoch of lowest validation soft size, probability, τ 0.1 |  | 5 / 274 | 0.536 / 0.620 | 0.541 | 0.622 | +0.081 [+0.074, +0.088] |  |  | +0.085 | 0.952 [0.946, 0.957] | 0.954 [0.948, 0.960] |  |  |  |  |  |
| in-batch quantile, log-probability, τ 0.5 | 1.25 | 49 / 49 | 0.531 / 0.531 | 0.536 | 0.536 | +0.000 [+0.000, +0.000] | +0.006 [+0.002, +0.009] | +0.003 [-0.001, +0.006] | -0.001 | 0.949 [0.943, 0.955] | 0.949 [0.943, 0.955] | 0.529 | 0.540 | +0.010 [+0.008, +0.013] | 0.949 [0.943, 0.955] | 0.950 [0.944, 0.956] |
| in-batch quantile, probability, τ 0.1 | 2 | 26 / 26 | 0.533 / 0.533 | 0.550 | 0.550 | +0.000 [+0.000, +0.000] | +0.019 [+0.015, +0.023] | -0.072 [-0.079, -0.065] | +0.013 | 0.952 [0.946, 0.958] | 0.952 [0.946, 0.958] | 0.552 | 0.557 | +0.005 [+0.002, +0.008] | 0.952 [0.946, 0.958] | 0.953 [0.946, 0.958] |
| learned threshold, log-probability, τ 0.5 | 0.5 | 13 / 13 | 0.525 / 0.525 | 0.535 | 0.535 | +0.000 [+0.000, +0.000] | +0.004 [+0.001, +0.007] | +0.001 [-0.002, +0.004] | -0.002 | 0.952 [0.946, 0.958] | 0.952 [0.946, 0.958] | 0.569 | 0.615 | +0.045 [+0.041, +0.050] | 0.951 [0.944, 0.957] | 0.955 [0.949, 0.960] |
| learned threshold, probability, τ 0.1 | 0.1 | 12 / 296 | 0.531 / 0.630 | 0.530 | 0.630 | +0.101 [+0.093, +0.108] | +0.100 [+0.092, +0.108] | +0.009 [+0.006, +0.011] | +0.094 | 0.950 [0.944, 0.955] | 0.953 [0.946, 0.959] | 0.586 | 0.628 | +0.043 [+0.039, +0.047] | 0.951 [0.945, 0.957] | 0.953 [0.947, 0.959] |

## α = 0.05 (target coverage 0.95), 1-layer Transformer, qwen3_5_9b

Cross-entropy baseline (the start of every run, cp_ce_converged): at its epoch of lowest validation cross-entropy (17), validation relative set size 0.534, test relative set size 0.523, test coverage 0.950 [0.944, 0.956]; at its last epoch (500), test relative set size 0.597, test coverage 0.948 [0.941, 0.954].

| Run | Weight | Epoch, 150 / 300 | Val rel. size, 150 / 300 | Test rel. size, 150 | Test rel. size, 300 | 300 − 150 [95% CI] | 300 vs control [95% CI] | 300 vs like-for-like control [95% CI] | 300 vs baseline | Test coverage, 150 [95% CI] | Test coverage, 300 [95% CI] | Last epoch: test rel. size, 150 | Last epoch: test rel. size, 300 | Last epoch: 300 − 150 [95% CI] | Last epoch: test coverage, 150 [95% CI] | Last epoch: test coverage, 300 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy continued (control), lowest validation cross-entropy |  | 1 / 1 | 0.535 / 0.535 | 0.520 | 0.520 | +0.000 [+0.000, +0.000] |  |  | -0.003 | 0.950 [0.944, 0.955] | 0.950 [0.944, 0.955] | 0.586 | 0.594 | +0.008 [+0.005, +0.011] | 0.954 [0.947, 0.959] | 0.951 [0.945, 0.956] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 |  | 2 / 2 | 0.530 / 0.530 | 0.520 | 0.520 | +0.000 [+0.000, +0.000] |  |  | -0.003 | 0.949 [0.943, 0.954] | 0.949 [0.943, 0.954] |  |  |  |  |  |
| control at the epoch of lowest validation soft size, probability, τ 0.1 |  | 149 / 295 | 0.582 / 0.599 | 0.585 | 0.593 | +0.007 [+0.005, +0.010] |  |  | +0.070 | 0.954 [0.947, 0.959] | 0.951 [0.945, 0.956] |  |  |  |  |  |
| control at the epoch of lowest validation soft size, probability, τ 1 |  | 2 / 2 | 0.530 / 0.530 | 0.520 | 0.520 | +0.000 [+0.000, +0.000] |  |  | -0.003 | 0.949 [0.943, 0.954] | 0.949 [0.943, 0.954] |  |  |  |  |  |
| in-batch quantile, log-probability, τ 0.5 | 2 | 66 / 66 | 0.520 / 0.520 | 0.519 | 0.519 | +0.000 [+0.000, +0.000] | -0.001 [-0.005, +0.004] | -0.000 [-0.004, +0.004] | -0.003 | 0.946 [0.939, 0.952] | 0.946 [0.939, 0.952] | 0.514 | 0.544 | +0.030 [+0.027, +0.032] | 0.947 [0.941, 0.953] | 0.951 [0.945, 0.957] |
| in-batch quantile, probability, τ 0.1 | 0.1 | 7 / 244 | 0.520 / 0.582 | 0.520 | 0.584 | +0.064 [+0.058, +0.070] | +0.064 [+0.059, +0.070] | -0.009 [-0.012, -0.006] | +0.061 | 0.949 [0.943, 0.954] | 0.951 [0.945, 0.957] | 0.552 | 0.581 | +0.029 [+0.026, +0.032] | 0.949 [0.943, 0.955] | 0.950 [0.943, 0.956] |
| learned threshold, log-probability, τ 0.5 | 1 | 6 / 6 | 0.517 / 0.517 | 0.515 | 0.515 | +0.000 [+0.000, +0.000] | -0.005 [-0.008, -0.002] | -0.005 [-0.008, -0.002] | -0.008 | 0.948 [0.942, 0.954] | 0.948 [0.942, 0.954] | 0.570 | 0.589 | +0.019 [+0.016, +0.022] | 0.947 [0.940, 0.953] | 0.946 [0.940, 0.952] |
| learned threshold, probability, τ 1 | 0.1 | 2 / 2 | 0.527 / 0.527 | 0.521 | 0.521 | +0.000 [+0.000, +0.000] | +0.001 [-0.001, +0.003] | +0.001 [-0.000, +0.002] | -0.002 | 0.951 [0.945, 0.956] | 0.951 [0.945, 0.956] | 0.571 | 0.590 | +0.019 [+0.016, +0.022] | 0.948 [0.942, 0.954] | 0.949 [0.942, 0.955] |

## α = 0.1 (target coverage 0.9), per-step MLP, qwen3_5_9b

Cross-entropy baseline (the start of every run, cp_ce_converged): at its epoch of lowest validation cross-entropy (14), validation relative set size 0.400, test relative set size 0.394, test coverage 0.900 [0.892, 0.909]; at its last epoch (500), test relative set size 0.482, test coverage 0.905 [0.897, 0.914].

| Run | Weight | Epoch, 150 / 300 | Val rel. size, 150 / 300 | Test rel. size, 150 | Test rel. size, 300 | 300 − 150 [95% CI] | 300 vs control [95% CI] | 300 vs like-for-like control [95% CI] | 300 vs baseline | Test coverage, 150 [95% CI] | Test coverage, 300 [95% CI] | Last epoch: test rel. size, 150 | Last epoch: test rel. size, 300 | Last epoch: 300 − 150 [95% CI] | Last epoch: test coverage, 150 [95% CI] | Last epoch: test coverage, 300 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy continued (control), lowest validation cross-entropy |  | 1 / 1 | 0.396 / 0.396 | 0.390 | 0.390 | +0.000 [+0.000, +0.000] |  |  | -0.004 | 0.900 [0.891, 0.909] | 0.900 [0.891, 0.909] | 0.423 | 0.469 | +0.046 [+0.042, +0.050] | 0.899 [0.890, 0.907] | 0.905 [0.897, 0.913] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 |  | 10 / 10 | 0.393 / 0.393 | 0.393 | 0.393 | +0.000 [+0.000, +0.000] |  |  | -0.001 | 0.901 [0.892, 0.910] | 0.901 [0.892, 0.910] |  |  |  |  |  |
| control at the epoch of lowest validation soft size, probability, τ 0.1 |  | 17 / 17 | 0.394 / 0.394 | 0.391 | 0.391 | +0.000 [+0.000, +0.000] |  |  | -0.003 | 0.900 [0.891, 0.909] | 0.900 [0.891, 0.909] |  |  |  |  |  |
| in-batch quantile, log-probability, τ 0.5 | 0.5 | 36 / 36 | 0.387 / 0.387 | 0.395 | 0.395 | +0.000 [+0.000, +0.000] | +0.005 [+0.002, +0.007] | +0.002 [-0.000, +0.005] | +0.001 | 0.901 [0.893, 0.910] | 0.901 [0.893, 0.910] | 0.391 | 0.411 | +0.020 [+0.017, +0.023] | 0.895 [0.887, 0.904] | 0.897 [0.888, 0.906] |
| in-batch quantile, probability, τ 0.1 | 0.5 | 19 / 19 | 0.393 / 0.393 | 0.392 | 0.392 | +0.000 [+0.000, +0.000] | +0.002 [-0.000, +0.004] | +0.001 [-0.001, +0.003] | -0.002 | 0.898 [0.889, 0.907] | 0.898 [0.889, 0.907] | 0.402 | 0.424 | +0.021 [+0.018, +0.024] | 0.898 [0.890, 0.907] | 0.897 [0.888, 0.906] |
| learned threshold, log-probability, τ 0.5 | 2 | 23 / 23 | 0.383 / 0.383 | 0.391 | 0.391 | +0.000 [+0.000, +0.000] | +0.000 [-0.003, +0.003] | -0.002 [-0.005, +0.001] | -0.003 | 0.902 [0.894, 0.910] | 0.902 [0.894, 0.910] | 0.420 | 0.477 | +0.057 [+0.052, +0.061] | 0.902 [0.893, 0.910] | 0.909 [0.901, 0.916] |
| learned threshold, probability, τ 0.1 | 0.75 | 4 / 4 | 0.391 / 0.391 | 0.395 | 0.395 | +0.000 [+0.000, +0.000] | +0.005 [+0.003, +0.006] | +0.004 [+0.001, +0.006] | +0.001 | 0.902 [0.893, 0.911] | 0.902 [0.893, 0.911] | 0.432 | 0.485 | +0.053 [+0.048, +0.057] | 0.901 [0.892, 0.910] | 0.909 [0.901, 0.918] |

## α = 0.1 (target coverage 0.9), 1-layer Transformer, qwen3_5_9b

Cross-entropy baseline (the start of every run, cp_ce_converged): at its epoch of lowest validation cross-entropy (17), validation relative set size 0.400, test relative set size 0.381, test coverage 0.898 [0.889, 0.907]; at its last epoch (500), test relative set size 0.451, test coverage 0.896 [0.887, 0.905].

| Run | Weight | Epoch, 150 / 300 | Val rel. size, 150 / 300 | Test rel. size, 150 | Test rel. size, 300 | 300 − 150 [95% CI] | 300 vs control [95% CI] | 300 vs like-for-like control [95% CI] | 300 vs baseline | Test coverage, 150 [95% CI] | Test coverage, 300 [95% CI] | Last epoch: test rel. size, 150 | Last epoch: test rel. size, 300 | Last epoch: 300 − 150 [95% CI] | Last epoch: test coverage, 150 [95% CI] | Last epoch: test coverage, 300 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy continued (control), lowest validation cross-entropy |  | 1 / 1 | 0.396 / 0.396 | 0.380 | 0.380 | +0.000 [+0.000, +0.000] |  |  | -0.001 | 0.899 [0.891, 0.908] | 0.899 [0.891, 0.908] | 0.426 | 0.449 | +0.023 [+0.020, +0.025] | 0.898 [0.889, 0.906] | 0.900 [0.891, 0.909] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 |  | 18 / 18 | 0.393 / 0.393 | 0.383 | 0.383 | +0.000 [+0.000, +0.000] |  |  | +0.001 | 0.898 [0.889, 0.906] | 0.898 [0.889, 0.906] |  |  |  |  |  |
| control at the epoch of lowest validation soft size, probability, τ 0.1 |  | 1 / 1 | 0.396 / 0.396 | 0.380 | 0.380 | +0.000 [+0.000, +0.000] |  |  | -0.001 | 0.899 [0.891, 0.908] | 0.899 [0.891, 0.908] |  |  |  |  |  |
| control at the epoch of lowest validation soft size, probability, τ 1 |  | 1 / 1 | 0.396 / 0.396 | 0.380 | 0.380 | +0.000 [+0.000, +0.000] |  |  | -0.001 | 0.899 [0.891, 0.908] | 0.899 [0.891, 0.908] |  |  |  |  |  |
| in-batch quantile, log-probability, τ 0.5 | 0.25 | 14 / 14 | 0.382 / 0.382 | 0.378 | 0.378 | +0.000 [+0.000, +0.000] | -0.002 [-0.005, +0.001] | -0.005 [-0.008, -0.002] | -0.003 | 0.896 [0.888, 0.905] | 0.896 [0.888, 0.905] | 0.402 | 0.420 | +0.017 [+0.014, +0.020] | 0.891 [0.881, 0.900] | 0.890 [0.881, 0.899] |
| in-batch quantile, probability, τ 0.1 | 0.1 | 11 / 11 | 0.387 / 0.387 | 0.380 | 0.380 | +0.000 [+0.000, +0.000] | -0.000 [-0.003, +0.002] | -0.000 [-0.003, +0.002] | -0.001 | 0.899 [0.891, 0.908] | 0.899 [0.891, 0.908] | 0.410 | 0.425 | +0.016 [+0.013, +0.018] | 0.894 [0.885, 0.903] | 0.892 [0.883, 0.901] |
| learned threshold, log-probability, τ 0.5 | 1.5 | 14 / 14 | 0.387 / 0.387 | 0.374 | 0.374 | +0.000 [+0.000, +0.000] | -0.006 [-0.009, -0.003] | -0.009 [-0.012, -0.006] | -0.007 | 0.895 [0.887, 0.903] | 0.895 [0.887, 0.903] | 0.434 | 0.465 | +0.030 [+0.027, +0.034] | 0.899 [0.890, 0.907] | 0.901 [0.893, 0.910] |
| learned threshold, probability, τ 1 | 0.1 | 2 / 2 | 0.392 / 0.392 | 0.377 | 0.377 | +0.000 [+0.000, +0.000] | -0.004 [-0.005, -0.002] | -0.004 [-0.005, -0.002] | -0.005 | 0.901 [0.893, 0.909] | 0.901 [0.893, 0.909] | 0.421 | 0.448 | +0.027 [+0.024, +0.030] | 0.896 [0.887, 0.905] | 0.899 [0.891, 0.908] |

## α = 0.2 (target coverage 0.8), per-step MLP, qwen3_5_9b

Cross-entropy baseline (the start of every run, cp_ce_converged): at its epoch of lowest validation cross-entropy (14), validation relative set size 0.256, test relative set size 0.250, test coverage 0.801 [0.790, 0.813]; at its last epoch (500), test relative set size 0.317, test coverage 0.799 [0.787, 0.812].

| Run | Weight | Epoch, 150 / 300 | Val rel. size, 150 / 300 | Test rel. size, 150 | Test rel. size, 300 | 300 − 150 [95% CI] | 300 vs control [95% CI] | 300 vs like-for-like control [95% CI] | 300 vs baseline | Test coverage, 150 [95% CI] | Test coverage, 300 [95% CI] | Last epoch: test rel. size, 150 | Last epoch: test rel. size, 300 | Last epoch: 300 − 150 [95% CI] | Last epoch: test coverage, 150 [95% CI] | Last epoch: test coverage, 300 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy continued (control), lowest validation cross-entropy |  | 1 / 1 | 0.254 / 0.254 | 0.248 | 0.248 | +0.000 [+0.000, +0.000] |  |  | -0.002 | 0.803 [0.790, 0.814] | 0.803 [0.790, 0.814] | 0.271 | 0.303 | +0.033 [+0.029, +0.036] | 0.802 [0.791, 0.814] | 0.808 [0.797, 0.820] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 |  | 24 / 24 | 0.252 / 0.252 | 0.249 | 0.249 | +0.000 [+0.000, +0.000] |  |  | -0.001 | 0.803 [0.791, 0.815] | 0.803 [0.791, 0.815] |  |  |  |  |  |
| control at the epoch of lowest validation soft size, probability, τ 0.1 |  | 14 / 14 | 0.251 / 0.251 | 0.250 | 0.250 | +0.000 [+0.000, +0.000] |  |  | -0.000 | 0.802 [0.791, 0.814] | 0.802 [0.791, 0.814] |  |  |  |  |  |
| in-batch quantile, log-probability, τ 0.5 | 1.5 | 104 / 78 | 0.248 / 0.251 | 0.246 | 0.249 | +0.003 [+0.001, +0.004] | +0.001 [-0.001, +0.003] | +0.000 [-0.002, +0.002] | -0.001 | 0.796 [0.785, 0.809] | 0.798 [0.786, 0.810] | 0.247 | 0.247 | -0.000 [-0.002, +0.002] | 0.799 [0.787, 0.811] | 0.792 [0.780, 0.803] |
| in-batch quantile, probability, τ 0.1 | 0.5 | 16 / 16 | 0.250 / 0.250 | 0.250 | 0.250 | +0.000 [+0.000, +0.000] | +0.002 [-0.000, +0.003] | +0.000 [-0.002, +0.002] | +0.000 | 0.802 [0.790, 0.814] | 0.802 [0.790, 0.814] | 0.252 | 0.263 | +0.011 [+0.009, +0.013] | 0.797 [0.785, 0.809] | 0.798 [0.786, 0.809] |
| learned threshold, log-probability, τ 0.5 | 1 | 9 / 9 | 0.248 / 0.248 | 0.252 | 0.252 | +0.000 [+0.000, +0.000] | +0.004 [+0.002, +0.006] | +0.003 [+0.002, +0.005] | +0.002 | 0.807 [0.796, 0.819] | 0.807 [0.796, 0.819] | 0.273 | 0.312 | +0.040 [+0.036, +0.043] | 0.803 [0.791, 0.814] | 0.808 [0.797, 0.820] |
| learned threshold, probability, τ 0.1 | 2 | 9 / 9 | 0.249 / 0.249 | 0.253 | 0.253 | +0.000 [+0.000, +0.000] | +0.005 [+0.003, +0.007] | +0.004 [+0.002, +0.005] | +0.003 | 0.806 [0.794, 0.817] | 0.806 [0.794, 0.817] | 0.273 | 0.315 | +0.042 [+0.039, +0.046] | 0.802 [0.791, 0.814] | 0.808 [0.797, 0.821] |

## α = 0.2 (target coverage 0.8), 1-layer Transformer, qwen3_5_9b

Cross-entropy baseline (the start of every run, cp_ce_converged): at its epoch of lowest validation cross-entropy (17), validation relative set size 0.253, test relative set size 0.245, test coverage 0.803 [0.792, 0.815]; at its last epoch (500), test relative set size 0.295, test coverage 0.805 [0.793, 0.817].

| Run | Weight | Epoch, 150 / 300 | Val rel. size, 150 / 300 | Test rel. size, 150 | Test rel. size, 300 | 300 − 150 [95% CI] | 300 vs control [95% CI] | 300 vs like-for-like control [95% CI] | 300 vs baseline | Test coverage, 150 [95% CI] | Test coverage, 300 [95% CI] | Last epoch: test rel. size, 150 | Last epoch: test rel. size, 300 | Last epoch: 300 − 150 [95% CI] | Last epoch: test coverage, 150 [95% CI] | Last epoch: test coverage, 300 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy continued (control), lowest validation cross-entropy |  | 1 / 1 | 0.253 / 0.253 | 0.246 | 0.246 | +0.000 [+0.000, +0.000] |  |  | +0.001 | 0.805 [0.794, 0.816] | 0.805 [0.794, 0.816] | 0.273 | 0.288 | +0.014 [+0.012, +0.016] | 0.796 [0.784, 0.808] | 0.796 [0.783, 0.807] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 |  | 9 / 9 | 0.246 / 0.246 | 0.245 | 0.245 | +0.000 [+0.000, +0.000] |  |  | +0.001 | 0.801 [0.789, 0.812] | 0.801 [0.789, 0.812] |  |  |  |  |  |
| control at the epoch of lowest validation soft size, probability, τ 0.1 |  | 12 / 12 | 0.247 / 0.247 | 0.248 | 0.248 | +0.000 [+0.000, +0.000] |  |  | +0.003 | 0.802 [0.790, 0.814] | 0.802 [0.790, 0.814] |  |  |  |  |  |
| control at the epoch of lowest validation soft size, probability, τ 1 |  | 1 / 1 | 0.253 / 0.253 | 0.246 | 0.246 | +0.000 [+0.000, +0.000] |  |  | +0.001 | 0.805 [0.794, 0.816] | 0.805 [0.794, 0.816] |  |  |  |  |  |
| in-batch quantile, log-probability, τ 0.5 | 0.1 | 15 / 15 | 0.245 / 0.245 | 0.241 | 0.241 | +0.000 [+0.000, +0.000] | -0.004 [-0.006, -0.002] | -0.004 [-0.006, -0.002] | -0.003 | 0.793 [0.781, 0.805] | 0.793 [0.781, 0.805] | 0.269 | 0.283 | +0.014 [+0.012, +0.016] | 0.800 [0.789, 0.812] | 0.796 [0.784, 0.808] |
| in-batch quantile, probability, τ 1 | 0.5 | 10 / 10 | 0.246 / 0.246 | 0.243 | 0.243 | +0.000 [+0.000, +0.000] | -0.003 [-0.004, -0.001] | -0.003 [-0.004, -0.001] | -0.002 | 0.797 [0.786, 0.809] | 0.797 [0.786, 0.809] | 0.266 | 0.283 | +0.017 [+0.015, +0.019] | 0.795 [0.783, 0.807] | 0.796 [0.784, 0.809] |
| learned threshold, log-probability, τ 0.5 | 1.5 | 9 / 9 | 0.244 / 0.244 | 0.245 | 0.245 | +0.000 [+0.000, +0.000] | -0.000 [-0.002, +0.002] | -0.000 [-0.002, +0.001] | +0.000 | 0.806 [0.795, 0.818] | 0.806 [0.795, 0.818] | 0.280 | 0.296 | +0.017 [+0.014, +0.019] | 0.799 [0.787, 0.811] | 0.801 [0.790, 0.813] |
| learned threshold, probability, τ 0.1 | 2 | 2 / 2 | 0.248 / 0.248 | 0.245 | 0.245 | +0.000 [+0.000, +0.000] | -0.000 [-0.002, +0.001] | -0.003 [-0.005, -0.001] | +0.000 | 0.805 [0.793, 0.816] | 0.805 [0.793, 0.816] | 0.281 | 0.296 | +0.015 [+0.012, +0.017] | 0.803 [0.791, 0.816] | 0.801 [0.789, 0.813] |

## Convergence

0 of 30 runs have a training loss that does not meet the 1% rule (relative change of the mean of the last 10% of epochs against the 10% before); the absolute change is given beside it, since a loss near zero can fail the relative rule on noise alone. The last column gives the same flag for the 150-epoch counterpart.

| Scorer | α | Run | Weight | Epochs | Cls: first N | Cls: stays from N | Cls: rel. change, last 10% | Cls: abs. change, last 10% | Cls: converged (1% rule) | Size: first N | Size: stays from N | Size: rel. change, last 10% | Size: abs. change, last 10% | Size: converged (1% rule) | 150-epoch run converged (cls / size) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 0.05 | cross-entropy continued (control) |  | 300 | 10 | 267 | 0.15% | +0.0015 | yes | not trained | | | |  | yes / – |
| per-step MLP | 0.05 | in-batch quantile, probability, τ 0.1 | 2 | 300 | 10 | 239 | 0.06% | -0.0008 | yes | 10 | 10 | 0.09% | -0.0005 | yes | yes / yes |
| per-step MLP | 0.05 | in-batch quantile, log-probability, τ 0.5 | 1.25 | 300 | 10 | 187 | 0.05% | -0.0007 | yes | 13 | 236 | 0.17% | -0.0006 | yes | yes / yes |
| per-step MLP | 0.05 | learned threshold, probability, τ 0.1 | 0.1 | 300 | 10 | 255 | 0.13% | -0.0013 | yes | 10 | 180 | 0.15% | -0.0008 | yes | yes / yes |
| per-step MLP | 0.05 | learned threshold, log-probability, τ 0.5 | 0.5 | 300 | 10 | 256 | 0.16% | -0.0017 | yes | 10 | 262 | 0.79% | -0.0019 | yes | yes / no |
| per-step MLP | 0.1 | cross-entropy continued (control) |  | 300 | 10 | 267 | 0.15% | +0.0015 | yes | not trained | | | |  | yes / – |
| per-step MLP | 0.1 | in-batch quantile, probability, τ 0.1 | 0.5 | 300 | 10 | 241 | 0.09% | -0.0011 | yes | 10 | 181 | 0.04% | -0.0002 | yes | yes / yes |
| per-step MLP | 0.1 | in-batch quantile, log-probability, τ 0.5 | 0.5 | 300 | 10 | 239 | 0.08% | -0.0010 | yes | 10 | 262 | 0.36% | -0.0009 | yes | yes / yes |
| per-step MLP | 0.1 | learned threshold, probability, τ 0.1 | 0.75 | 300 | 10 | 256 | 0.13% | -0.0013 | yes | 10 | 263 | 0.09% | -0.0004 | yes | yes / yes |
| per-step MLP | 0.1 | learned threshold, log-probability, τ 0.5 | 2 | 300 | 10 | 259 | 0.19% | -0.0020 | yes | 10 | 267 | 0.43% | -0.0007 | yes | yes / no |
| per-step MLP | 0.2 | cross-entropy continued (control) |  | 300 | 10 | 267 | 0.15% | +0.0015 | yes | not trained | | | |  | yes / – |
| per-step MLP | 0.2 | in-batch quantile, probability, τ 0.1 | 0.5 | 300 | 10 | 239 | 0.04% | -0.0005 | yes | 10 | 264 | 0.69% | -0.0024 | yes | yes / yes |
| per-step MLP | 0.2 | in-batch quantile, log-probability, τ 0.5 | 1.5 | 300 | 10 | 220 | 0.02% | -0.0003 | yes | 10 | 222 | 0.24% | -0.0004 | yes | yes / yes |
| per-step MLP | 0.2 | learned threshold, probability, τ 0.1 | 2 | 300 | 10 | 256 | 0.13% | -0.0013 | yes | 10 | 270 | 0.39% | -0.0010 | yes | yes / yes |
| per-step MLP | 0.2 | learned threshold, log-probability, τ 0.5 | 1 | 300 | 10 | 258 | 0.15% | -0.0015 | yes | 10 | 267 | 0.33% | -0.0003 | yes | yes / yes |
| 1-layer Transformer | 0.05 | cross-entropy continued (control) |  | 300 | 10 | 247 | 0.27% | -0.0021 | yes | not trained | | | |  | yes / – |
| 1-layer Transformer | 0.05 | in-batch quantile, probability, τ 0.1 | 0.1 | 300 | 10 | 251 | 0.39% | -0.0036 | yes | 10 | 180 | 0.03% | +0.0002 | yes | yes / yes |
| 1-layer Transformer | 0.05 | in-batch quantile, log-probability, τ 0.5 | 2 | 300 | 10 | 221 | 0.06% | -0.0009 | yes | 13 | 246 | 0.18% | +0.0005 | yes | yes / no |
| 1-layer Transformer | 0.05 | learned threshold, probability, τ 1 | 0.1 | 300 | 10 | 251 | 0.31% | -0.0024 | yes | 10 | 10 | 0.02% | -0.0001 | yes | yes / yes |
| 1-layer Transformer | 0.05 | learned threshold, log-probability, τ 0.5 | 1 | 300 | 10 | 252 | 0.18% | -0.0014 | yes | 10 | 257 | 0.04% | -0.0001 | yes | yes / no |
| 1-layer Transformer | 0.1 | cross-entropy continued (control) |  | 300 | 10 | 247 | 0.27% | -0.0021 | yes | not trained | | | |  | yes / – |
| 1-layer Transformer | 0.1 | in-batch quantile, probability, τ 0.1 | 0.1 | 300 | 10 | 251 | 0.41% | -0.0038 | yes | 10 | 234 | 0.08% | -0.0003 | yes | yes / yes |
| 1-layer Transformer | 0.1 | in-batch quantile, log-probability, τ 0.5 | 0.25 | 300 | 10 | 250 | 0.35% | -0.0033 | yes | 12 | 266 | 0.25% | -0.0004 | yes | yes / no |
| 1-layer Transformer | 0.1 | learned threshold, probability, τ 1 | 0.1 | 300 | 10 | 251 | 0.31% | -0.0024 | yes | 10 | 10 | 0.02% | -0.0001 | yes | yes / yes |
| 1-layer Transformer | 0.1 | learned threshold, log-probability, τ 0.5 | 1.5 | 300 | 10 | 251 | 0.25% | -0.0020 | yes | 21 | 248 | 0.39% | -0.0005 | yes | yes / yes |
| 1-layer Transformer | 0.2 | cross-entropy continued (control) |  | 300 | 10 | 247 | 0.27% | -0.0021 | yes | not trained | | | |  | yes / – |
| 1-layer Transformer | 0.2 | in-batch quantile, probability, τ 1 | 0.5 | 300 | 10 | 251 | 0.41% | -0.0038 | yes | 10 | 170 | 0.02% | -0.0001 | yes | yes / yes |
| 1-layer Transformer | 0.2 | in-batch quantile, log-probability, τ 0.5 | 0.1 | 300 | 10 | 251 | 0.42% | -0.0039 | yes | 11 | 257 | 0.21% | -0.0002 | yes | yes / no |
| 1-layer Transformer | 0.2 | learned threshold, probability, τ 0.1 | 2 | 300 | 10 | 251 | 0.33% | -0.0026 | yes | 10 | 276 | 0.12% | +0.0002 | yes | yes / no |
| 1-layer Transformer | 0.2 | learned threshold, log-probability, τ 0.5 | 1.5 | 300 | 10 | 251 | 0.37% | -0.0029 | yes | 250 | 250 | 0.04% | -0.0000 | yes | yes / yes |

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
