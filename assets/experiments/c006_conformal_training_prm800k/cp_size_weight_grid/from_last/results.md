# cp_size_weight_grid on PRM800K, start from the last checkpoint

Every run starts from the last epoch (500) of the cross-entropy run of the same scorer (cp_ce_converged, `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged`) and trains for 150 more epochs with a fresh AdamW state (2 warm-up epochs), seed 0, batch 256, on all training traces (train_cls, train_size), with the optimiser settings of its scorer (per-step MLP: learning rate 0.0001, step schedule, weight decay 0.1, input dropout 0.3; 1-layer Transformer: learning rate 0.0001, step schedule, weight decay 0.1, input dropout 0.3). Fine-tunes: cross-entropy + weight × mean soft relative set size; the control continues with cross-entropy alone. Every run is trained and evaluated at its own α. Epochs count from 1 from the start of the fine-tune. Test: calibrated on the calibration split, evaluated on the test split. The baseline is the cross-entropy run the fine-tunes start from, evaluated from its saved logits at its epoch of lowest validation cross-entropy and at its last epoch.

**Selection.** The selected epoch of a fine-tune is the one with the lowest validation soft set size of its own set-size loss (same space and temperature as in training), at the threshold calibrated on validation at the run's α with the two-fold protocol of the validation set size: the validation split is cut into the same two fixed halves, the threshold is calibrated on one half (split conformal), the soft size is taken on the other, both ways, and the two are averaged. The training threshold is not used: on a model that fits its training traces it is far too small for held-out traces. The control's headline epoch is the one with the lowest validation cross-entropy; beside it, for each loss, the control at the epoch with the lowest validation soft size of that loss (same protocol), so every fine-tune has a like-for-like control (*vs like-for-like control*). Secondary checkpoints of every run: lowest validation cross-entropy, lowest calibrated validation relative set size at α, last epoch. In the headline, the weight per loss and threshold method is chosen by the calibrated real validation relative set size of the selected checkpoint (the soft losses are not comparable across losses), and for the last-epoch columns by that of the last epoch; every weight is in the full tables and the figures. Differences are test relative set size minus that of the comparison (negative = smaller sets). *Soft size of its loss at the test threshold* is the run's own set-size loss at the calibrated test threshold, beside the real test relative set size.

**Intervals.** Several traces share a problem, so intervals come from a bootstrap over problems, not traces: 1000 resamples of the 1000 test problems (5356 traces), threshold calibrated once on the whole calibration split; seed fixed, the same resamples for every checkpoint (paired). Coverage intervals are 95% percentile intervals; the intervals of the differences against a control are paired (the same resampled problems for both checkpoints). The point values are those of the whole calibration and test splits. Differences against the baseline have no interval.

## α = 0.05 (target coverage 0.95), per-step MLP, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 14 / 500 | 0.537 | 0.537 | | | | 0.948 [0.942, 0.954] | | 0.633 | | | 0.951 [0.945, 0.957] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 21 | 0.631 | 0.629 | | | +0.092 | 0.951 [0.945, 0.957] | | 0.638 | | +0.005 | 0.954 [0.947, 0.959] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 44 | 0.621 | 0.621 | | | +0.084 | 0.951 [0.945, 0.957] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 0.1 | | 145 | 0.649 | 0.640 | | | +0.103 | 0.954 [0.948, 0.960] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 25 | 0.626 | 0.621 | | | +0.085 | 0.947 [0.941, 0.953] | | | | | |
| log-probability, τ 0.5, learned threshold | 2 | 27 | 0.615 | 0.618 | -0.003 [-0.007, +0.001] | -0.011 [-0.015, -0.007] | +0.081 | 0.951 [0.945, 0.957] | 2 | 0.627 | -0.011 [-0.013, -0.008] | -0.006 | 0.950 [0.944, 0.956] |
| probability, τ 0.1, learned threshold | 0.1 | 112 | 0.646 | 0.627 | -0.013 [-0.015, -0.011] | -0.002 [-0.005, +0.002] | +0.090 | 0.949 [0.943, 0.955] | 0.1 | 0.629 | -0.009 [-0.011, -0.007] | -0.004 | 0.949 [0.943, 0.955] |
| probability, τ 1, learned threshold | 0.1 | 9 | 0.628 | 0.615 | -0.006 [-0.010, -0.003] | -0.014 [-0.017, -0.010] | +0.078 | 0.950 [0.944, 0.956] | 2 | 0.629 | -0.009 [-0.011, -0.007] | -0.004 | 0.949 [0.943, 0.956] |
| log-probability, τ 0.5, in-batch quantile | 2 | 49 | 0.585 | 0.605 | -0.016 [-0.021, -0.010] | -0.023 [-0.030, -0.017] | +0.069 | 0.956 [0.950, 0.962] | 2 | 0.586 | -0.052 [-0.056, -0.048] | -0.047 | 0.950 [0.944, 0.956] |
| probability, τ 0.1, in-batch quantile | 0.1 | 1 | 0.646 | 0.637 | -0.003 [-0.006, +0.001] | +0.009 [+0.005, +0.013] | +0.101 | 0.949 [0.943, 0.955] | 2 | 0.589 | -0.049 [-0.053, -0.046] | -0.044 | 0.952 [0.946, 0.958] |
| probability, τ 1, in-batch quantile | 1.25 | 67 | 0.607 | 0.610 | -0.011 [-0.016, -0.007] | -0.019 [-0.022, -0.014] | +0.073 | 0.950 [0.943, 0.955] | 1.5 | 0.609 | -0.029 [-0.031, -0.026] | -0.024 | 0.948 [0.941, 0.954] |

### α = 0.05 (target coverage 0.95), per-step MLP, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 44 / 21 / 44 / 150 | 0.619 | 0.621 | 0.621 | 0.629 | 0.621 | 0.638 | | | 0.951 | 0.954 | 0.371 | 0.373 | 0.662 | 0.801 | 0.904 | | 0.638 |
| control, selected by the validation soft size of probability, τ 0.1 | | 145 / 21 / 44 / 150 | 0.571 | 0.649 | 0.640 | 0.629 | 0.621 | 0.638 | | | 0.954 | 0.954 | 0.374 | 0.373 | 0.663 | 0.796 | 0.901 | | 0.638 |
| control, selected by the validation soft size of probability, τ 1 | | 25 / 21 / 44 / 150 | 0.516 | 0.626 | 0.621 | 0.629 | 0.621 | 0.638 | | | 0.947 | 0.954 | 0.372 | 0.373 | 0.668 | 0.799 | 0.903 | | 0.638 |
| log-probability, τ 0.5, learned threshold | 0.1 | 64 / 39 / 64 / 150 | 0.619 | 0.622 | 0.623 | 0.623 | 0.623 | 0.628 | +0.002 | -0.010 | 0.949 | 0.949 | 0.379 | 0.375 | 0.667 | 0.798 | 0.902 | 0.625 | 0.628 |
| log-probability, τ 0.5, learned threshold | 0.25 | 64 / 39 / 64 / 150 | 0.619 | 0.622 | 0.624 | 0.622 | 0.624 | 0.629 | +0.003 | -0.009 | 0.949 | 0.950 | 0.379 | 0.374 | 0.667 | 0.798 | 0.901 | 0.626 | 0.629 |
| log-probability, τ 0.5, learned threshold | 0.5 | 27 / 39 / 27 / 150 | 0.618 | 0.620 | 0.625 | 0.620 | 0.625 | 0.632 | +0.004 | -0.006 | 0.952 | 0.950 | 0.381 | 0.373 | 0.672 | 0.800 | 0.905 | 0.629 | 0.632 |
| log-probability, τ 0.5, learned threshold | 0.75 | 64 / 39 / 27 / 150 | 0.618 | 0.620 | 0.618 | 0.615 | 0.622 | 0.632 | -0.002 | -0.005 | 0.949 | 0.950 | 0.378 | 0.373 | 0.666 | 0.800 | 0.901 | 0.630 | 0.632 |
| log-probability, τ 0.5, learned threshold | 1 | 64 / 1 / 64 / 150 | 0.618 | 0.620 | 0.619 | 0.638 | 0.619 | 0.630 | -0.002 | -0.007 | 0.948 | 0.950 | 0.378 | 0.373 | 0.667 | 0.801 | 0.902 | 0.629 | 0.630 |
| log-probability, τ 0.5, learned threshold | 1.25 | 43 / 1 / 43 / 150 | 0.617 | 0.619 | 0.621 | 0.637 | 0.621 | 0.627 | +0.000 | -0.010 | 0.953 | 0.950 | 0.373 | 0.374 | 0.668 | 0.800 | 0.903 | 0.626 | 0.627 |
| log-probability, τ 0.5, learned threshold | 1.5 | 27 / 1 / 27 / 150 | 0.618 | 0.619 | 0.623 | 0.636 | 0.623 | 0.628 | +0.002 | -0.010 | 0.953 | 0.950 | 0.381 | 0.374 | 0.673 | 0.800 | 0.904 | 0.626 | 0.628 |
| log-probability, τ 0.5, learned threshold | 2 | 27 / 1 / 27 / 150 | 0.615 | 0.615 | 0.618 | 0.638 | 0.618 | 0.627 | -0.003 | -0.011 | 0.951 | 0.950 | 0.381 | 0.374 | 0.673 | 0.800 | 0.905 | 0.626 | 0.627 |
| probability, τ 0.1, learned threshold | 0.1 | 112 / 39 / 64 / 150 | 0.571 | 0.646 | 0.627 | 0.624 | 0.622 | 0.629 | -0.013 | -0.009 | 0.949 | 0.949 | 0.374 | 0.375 | 0.664 | 0.795 | 0.899 | 0.571 | 0.629 |
| probability, τ 0.1, learned threshold | 0.25 | 112 / 39 / 43 / 150 | 0.571 | 0.647 | 0.628 | 0.624 | 0.631 | 0.629 | -0.012 | -0.008 | 0.949 | 0.949 | 0.375 | 0.375 | 0.663 | 0.795 | 0.899 | 0.571 | 0.629 |
| probability, τ 0.1, learned threshold | 0.5 | 112 / 39 / 40 / 150 | 0.571 | 0.648 | 0.628 | 0.625 | 0.628 | 0.631 | -0.012 | -0.007 | 0.949 | 0.950 | 0.375 | 0.375 | 0.663 | 0.795 | 0.899 | 0.571 | 0.631 |
| probability, τ 0.1, learned threshold | 0.75 | 112 / 39 / 27 / 150 | 0.570 | 0.650 | 0.628 | 0.625 | 0.625 | 0.632 | -0.012 | -0.006 | 0.949 | 0.950 | 0.375 | 0.375 | 0.663 | 0.796 | 0.899 | 0.570 | 0.632 |
| probability, τ 0.1, learned threshold | 1 | 112 / 32 / 27 / 150 | 0.570 | 0.651 | 0.629 | 0.615 | 0.625 | 0.631 | -0.011 | -0.007 | 0.948 | 0.950 | 0.375 | 0.375 | 0.664 | 0.796 | 0.899 | 0.570 | 0.631 |
| probability, τ 0.1, learned threshold | 1.25 | 112 / 32 / 27 / 150 | 0.570 | 0.652 | 0.628 | 0.615 | 0.625 | 0.631 | -0.012 | -0.007 | 0.948 | 0.950 | 0.375 | 0.375 | 0.664 | 0.796 | 0.899 | 0.569 | 0.631 |
| probability, τ 0.1, learned threshold | 1.5 | 112 / 32 / 27 / 150 | 0.569 | 0.653 | 0.629 | 0.615 | 0.626 | 0.633 | -0.011 | -0.005 | 0.948 | 0.950 | 0.375 | 0.375 | 0.664 | 0.796 | 0.899 | 0.569 | 0.633 |
| probability, τ 0.1, learned threshold | 2 | 112 / 32 / 27 / 150 | 0.568 | 0.656 | 0.632 | 0.616 | 0.626 | 0.636 | -0.008 | -0.002 | 0.948 | 0.951 | 0.375 | 0.374 | 0.665 | 0.796 | 0.900 | 0.568 | 0.636 |
| probability, τ 1, learned threshold | 0.1 | 9 / 39 / 64 / 150 | 0.516 | 0.628 | 0.615 | 0.623 | 0.622 | 0.629 | -0.006 | -0.009 | 0.950 | 0.949 | 0.372 | 0.375 | 0.666 | 0.807 | 0.912 | 0.516 | 0.629 |
| probability, τ 1, learned threshold | 0.25 | 9 / 39 / 64 / 150 | 0.516 | 0.628 | 0.615 | 0.623 | 0.622 | 0.629 | -0.006 | -0.009 | 0.950 | 0.949 | 0.372 | 0.375 | 0.666 | 0.807 | 0.912 | 0.516 | 0.629 |
| probability, τ 1, learned threshold | 0.5 | 9 / 39 / 64 / 150 | 0.516 | 0.628 | 0.615 | 0.623 | 0.622 | 0.629 | -0.006 | -0.009 | 0.950 | 0.949 | 0.372 | 0.375 | 0.666 | 0.807 | 0.912 | 0.516 | 0.629 |
| probability, τ 1, learned threshold | 0.75 | 9 / 39 / 64 / 150 | 0.516 | 0.628 | 0.615 | 0.623 | 0.622 | 0.629 | -0.006 | -0.009 | 0.950 | 0.949 | 0.372 | 0.375 | 0.666 | 0.807 | 0.912 | 0.516 | 0.629 |
| probability, τ 1, learned threshold | 1 | 9 / 39 / 64 / 150 | 0.516 | 0.628 | 0.615 | 0.623 | 0.622 | 0.629 | -0.006 | -0.009 | 0.950 | 0.949 | 0.372 | 0.375 | 0.666 | 0.807 | 0.912 | 0.516 | 0.629 |
| probability, τ 1, learned threshold | 1.25 | 9 / 39 / 64 / 150 | 0.516 | 0.629 | 0.615 | 0.623 | 0.622 | 0.629 | -0.006 | -0.009 | 0.950 | 0.949 | 0.372 | 0.375 | 0.666 | 0.807 | 0.912 | 0.516 | 0.629 |
| probability, τ 1, learned threshold | 1.5 | 9 / 39 / 64 / 150 | 0.516 | 0.629 | 0.615 | 0.623 | 0.622 | 0.629 | -0.006 | -0.009 | 0.950 | 0.949 | 0.372 | 0.375 | 0.666 | 0.807 | 0.912 | 0.516 | 0.629 |
| probability, τ 1, learned threshold | 2 | 9 / 39 / 64 / 150 | 0.516 | 0.629 | 0.616 | 0.623 | 0.622 | 0.629 | -0.006 | -0.009 | 0.950 | 0.949 | 0.372 | 0.375 | 0.666 | 0.807 | 0.912 | 0.516 | 0.629 |
| log-probability, τ 0.5, in-batch quantile | 0.1 | 67 / 42 / 67 / 150 | 0.607 | 0.611 | 0.612 | 0.624 | 0.612 | 0.614 | -0.009 | -0.024 | 0.950 | 0.948 | 0.379 | 0.374 | 0.667 | 0.803 | 0.905 | 0.612 | 0.614 |
| log-probability, τ 0.5, in-batch quantile | 0.25 | 39 / 47 / 39 / 150 | 0.608 | 0.611 | 0.613 | 0.618 | 0.613 | 0.610 | -0.008 | -0.027 | 0.950 | 0.948 | 0.377 | 0.374 | 0.665 | 0.796 | 0.905 | 0.609 | 0.610 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 67 / 49 / 70 / 150 | 0.605 | 0.608 | 0.616 | 0.598 | 0.599 | 0.617 | -0.005 | -0.021 | 0.953 | 0.950 | 0.378 | 0.377 | 0.668 | 0.801 | 0.903 | 0.615 | 0.617 |
| log-probability, τ 0.5, in-batch quantile | 0.75 | 50 / 42 / 50 / 150 | 0.599 | 0.601 | 0.605 | 0.604 | 0.605 | 0.601 | -0.016 | -0.037 | 0.951 | 0.949 | 0.377 | 0.380 | 0.667 | 0.801 | 0.906 | 0.599 | 0.601 |
| log-probability, τ 0.5, in-batch quantile | 1 | 30 / 40 / 30 / 150 | 0.596 | 0.598 | 0.601 | 0.604 | 0.601 | 0.604 | -0.020 | -0.034 | 0.949 | 0.951 | 0.377 | 0.381 | 0.667 | 0.801 | 0.904 | 0.602 | 0.604 |
| log-probability, τ 0.5, in-batch quantile | 1.25 | 47 / 44 / 47 / 150 | 0.595 | 0.597 | 0.597 | 0.602 | 0.597 | 0.595 | -0.024 | -0.043 | 0.950 | 0.951 | 0.381 | 0.383 | 0.662 | 0.805 | 0.907 | 0.593 | 0.595 |
| log-probability, τ 0.5, in-batch quantile | 1.5 | 62 / 56 / 62 / 150 | 0.593 | 0.595 | 0.591 | 0.596 | 0.591 | 0.587 | -0.030 | -0.050 | 0.951 | 0.948 | 0.385 | 0.379 | 0.674 | 0.802 | 0.908 | 0.586 | 0.587 |
| log-probability, τ 0.5, in-batch quantile | 2 | 49 / 77 / 49 / 150 | 0.582 | 0.585 | 0.605 | 0.577 | 0.605 | 0.586 | -0.016 | -0.052 | 0.956 | 0.950 | 0.375 | 0.389 | 0.674 | 0.803 | 0.908 | 0.585 | 0.586 |
| probability, τ 0.1, in-batch quantile | 0.1 | 1 / 42 / 67 / 150 | 0.572 | 0.646 | 0.637 | 0.625 | 0.612 | 0.615 | -0.003 | -0.023 | 0.949 | 0.948 | 0.370 | 0.374 | 0.666 | 0.799 | 0.905 | 0.573 | 0.615 |
| probability, τ 0.1, in-batch quantile | 0.25 | 1 / 42 / 67 / 150 | 0.572 | 0.646 | 0.642 | 0.614 | 0.604 | 0.614 | +0.002 | -0.023 | 0.950 | 0.948 | 0.371 | 0.373 | 0.665 | 0.798 | 0.904 | 0.574 | 0.614 |
| probability, τ 0.1, in-batch quantile | 0.5 | 1 / 42 / 66 / 150 | 0.572 | 0.651 | 0.637 | 0.621 | 0.602 | 0.606 | -0.003 | -0.032 | 0.950 | 0.949 | 0.368 | 0.376 | 0.665 | 0.798 | 0.904 | 0.575 | 0.606 |
| probability, τ 0.1, in-batch quantile | 0.75 | 1 / 42 / 67 / 150 | 0.573 | 0.654 | 0.637 | 0.606 | 0.598 | 0.609 | -0.003 | -0.029 | 0.951 | 0.949 | 0.369 | 0.378 | 0.667 | 0.797 | 0.905 | 0.577 | 0.609 |
| probability, τ 0.1, in-batch quantile | 1 | 1 / 44 / 51 / 150 | 0.573 | 0.651 | 0.643 | 0.607 | 0.601 | 0.599 | +0.003 | -0.039 | 0.953 | 0.950 | 0.368 | 0.379 | 0.665 | 0.796 | 0.903 | 0.578 | 0.599 |
| probability, τ 0.1, in-batch quantile | 1.25 | 1 / 77 / 49 / 150 | 0.573 | 0.655 | 0.638 | 0.596 | 0.603 | 0.597 | -0.002 | -0.041 | 0.950 | 0.949 | 0.367 | 0.384 | 0.666 | 0.796 | 0.904 | 0.579 | 0.597 |
| probability, τ 0.1, in-batch quantile | 1.5 | 1 / 79 / 67 / 150 | 0.573 | 0.659 | 0.634 | 0.598 | 0.604 | 0.600 | -0.006 | -0.038 | 0.950 | 0.948 | 0.370 | 0.385 | 0.661 | 0.796 | 0.904 | 0.580 | 0.600 |
| probability, τ 0.1, in-batch quantile | 2 | 1 / 86 / 42 / 150 | 0.573 | 0.657 | 0.648 | 0.586 | 0.595 | 0.589 | +0.007 | -0.049 | 0.953 | 0.952 | 0.363 | 0.389 | 0.661 | 0.791 | 0.903 | 0.582 | 0.589 |
| probability, τ 1, in-batch quantile | 0.1 | 67 / 42 / 67 / 150 | 0.516 | 0.611 | 0.607 | 0.626 | 0.607 | 0.616 | -0.014 | -0.022 | 0.948 | 0.949 | 0.380 | 0.372 | 0.667 | 0.802 | 0.906 | 0.516 | 0.616 |
| probability, τ 1, in-batch quantile | 0.25 | 67 / 42 / 67 / 150 | 0.516 | 0.612 | 0.608 | 0.625 | 0.608 | 0.617 | -0.014 | -0.021 | 0.948 | 0.949 | 0.380 | 0.372 | 0.668 | 0.802 | 0.905 | 0.516 | 0.617 |
| probability, τ 1, in-batch quantile | 0.5 | 67 / 42 / 67 / 150 | 0.516 | 0.613 | 0.610 | 0.624 | 0.610 | 0.616 | -0.011 | -0.022 | 0.949 | 0.949 | 0.380 | 0.373 | 0.668 | 0.802 | 0.906 | 0.516 | 0.616 |
| probability, τ 1, in-batch quantile | 0.75 | 67 / 42 / 67 / 150 | 0.516 | 0.610 | 0.613 | 0.624 | 0.613 | 0.615 | -0.009 | -0.023 | 0.951 | 0.949 | 0.379 | 0.373 | 0.669 | 0.803 | 0.906 | 0.516 | 0.615 |
| probability, τ 1, in-batch quantile | 1 | 67 / 42 / 67 / 150 | 0.516 | 0.610 | 0.614 | 0.622 | 0.614 | 0.612 | -0.008 | -0.025 | 0.950 | 0.948 | 0.379 | 0.373 | 0.669 | 0.803 | 0.906 | 0.516 | 0.612 |
| probability, τ 1, in-batch quantile | 1.25 | 67 / 42 / 67 / 150 | 0.516 | 0.607 | 0.610 | 0.617 | 0.610 | 0.613 | -0.011 | -0.025 | 0.950 | 0.948 | 0.378 | 0.374 | 0.669 | 0.802 | 0.904 | 0.516 | 0.613 |
| probability, τ 1, in-batch quantile | 1.5 | 67 / 42 / 67 / 150 | 0.516 | 0.611 | 0.609 | 0.620 | 0.609 | 0.609 | -0.012 | -0.029 | 0.951 | 0.948 | 0.381 | 0.376 | 0.669 | 0.803 | 0.905 | 0.516 | 0.609 |
| probability, τ 1, in-batch quantile | 2 | 67 / 42 / 30 / 150 | 0.516 | 0.617 | 0.606 | 0.619 | 0.614 | 0.613 | -0.015 | -0.025 | 0.950 | 0.948 | 0.379 | 0.373 | 0.669 | 0.804 | 0.904 | 0.516 | 0.613 |

## α = 0.05 (target coverage 0.95), 1-layer Transformer, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 17 / 500 | 0.534 | 0.523 | | | | 0.950 [0.944, 0.956] | | 0.597 | | | 0.948 [0.941, 0.954] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 15 | 0.614 | 0.600 | | | +0.078 | 0.950 [0.943, 0.956] | | 0.604 | | +0.007 | 0.946 [0.940, 0.953] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 11 | 0.598 | 0.596 | | | +0.073 | 0.950 [0.944, 0.956] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 0.1 | | 146 | 0.619 | 0.603 | | | +0.081 | 0.946 [0.940, 0.953] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 143 | 0.619 | 0.605 | | | +0.083 | 0.947 [0.940, 0.953] | | | | | |
| log-probability, τ 0.5, learned threshold | 1 | 6 | 0.599 | 0.595 | -0.000 [-0.003, +0.002] | -0.005 [-0.008, -0.002] | +0.073 | 0.948 [0.941, 0.954] | 0.1 | 0.607 | +0.003 [+0.001, +0.005] | +0.010 | 0.949 [0.943, 0.956] |
| probability, τ 0.1, learned threshold | 2 | 112 | 0.615 | 0.609 | +0.006 [+0.004, +0.008] | +0.009 [+0.006, +0.012] | +0.087 | 0.950 [0.943, 0.956] | 0.1 | 0.607 | +0.003 [+0.001, +0.005] | +0.010 | 0.950 [0.943, 0.956] |
| probability, τ 1, learned threshold | 0.1 | 131 | 0.613 | 0.607 | +0.001 [-0.000, +0.003] | +0.006 [+0.004, +0.009] | +0.084 | 0.948 [0.942, 0.955] | 0.25 | 0.607 | +0.003 [+0.001, +0.005] | +0.010 | 0.949 [0.943, 0.956] |
| log-probability, τ 0.5, in-batch quantile | 1 | 8 | 0.588 | 0.587 | -0.009 [-0.012, -0.005] | -0.013 [-0.016, -0.010] | +0.065 | 0.950 [0.944, 0.956] | 1.25 | 0.593 | -0.010 [-0.013, -0.008] | -0.004 | 0.948 [0.941, 0.954] |
| probability, τ 0.1, in-batch quantile | 1.5 | 1 | 0.604 | 0.597 | -0.006 [-0.009, -0.004] | -0.003 [-0.006, -0.000] | +0.075 | 0.949 [0.943, 0.956] | 2 | 0.581 | -0.022 [-0.026, -0.019] | -0.016 | 0.948 [0.942, 0.955] |
| probability, τ 1, in-batch quantile | 1 | 62 | 0.595 | 0.596 | -0.009 [-0.012, -0.007] | -0.004 [-0.008, -0.001] | +0.073 | 0.949 [0.942, 0.955] | 2 | 0.599 | -0.005 [-0.007, -0.003] | +0.002 | 0.951 [0.945, 0.957] |

### α = 0.05 (target coverage 0.95), 1-layer Transformer, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 11 / 15 / 11 / 150 | 0.598 | 0.598 | 0.596 | 0.600 | 0.596 | 0.604 | | | 0.950 | 0.946 | 0.396 | 0.393 | 0.669 | 0.804 | 0.907 | | 0.604 |
| control, selected by the validation soft size of probability, τ 0.1 | | 146 / 15 / 11 / 150 | 0.569 | 0.619 | 0.603 | 0.600 | 0.596 | 0.604 | | | 0.946 | 0.946 | 0.394 | 0.393 | 0.665 | 0.800 | 0.901 | | 0.604 |
| control, selected by the validation soft size of probability, τ 1 | | 143 / 15 / 11 / 150 | 0.516 | 0.619 | 0.605 | 0.600 | 0.596 | 0.604 | | | 0.947 | 0.946 | 0.393 | 0.393 | 0.664 | 0.801 | 0.902 | | 0.604 |
| log-probability, τ 0.5, learned threshold | 0.1 | 11 / 17 / 9 / 150 | 0.599 | 0.600 | 0.590 | 0.594 | 0.587 | 0.607 | -0.006 | +0.003 | 0.949 | 0.949 | 0.392 | 0.394 | 0.670 | 0.804 | 0.903 | 0.605 | 0.607 |
| log-probability, τ 0.5, learned threshold | 0.25 | 11 / 17 / 9 / 150 | 0.600 | 0.601 | 0.590 | 0.595 | 0.589 | 0.606 | -0.006 | +0.003 | 0.949 | 0.949 | 0.392 | 0.394 | 0.670 | 0.805 | 0.903 | 0.605 | 0.606 |
| log-probability, τ 0.5, learned threshold | 0.5 | 11 / 1 / 6 / 150 | 0.600 | 0.601 | 0.591 | 0.599 | 0.594 | 0.606 | -0.005 | +0.002 | 0.949 | 0.949 | 0.394 | 0.394 | 0.671 | 0.804 | 0.904 | 0.605 | 0.606 |
| log-probability, τ 0.5, learned threshold | 0.75 | 6 / 1 / 6 / 150 | 0.600 | 0.601 | 0.593 | 0.598 | 0.593 | 0.608 | -0.003 | +0.005 | 0.947 | 0.949 | 0.395 | 0.395 | 0.667 | 0.801 | 0.905 | 0.607 | 0.608 |
| log-probability, τ 0.5, learned threshold | 1 | 6 / 1 / 6 / 150 | 0.599 | 0.599 | 0.595 | 0.599 | 0.595 | 0.610 | -0.000 | +0.006 | 0.948 | 0.949 | 0.394 | 0.393 | 0.666 | 0.801 | 0.905 | 0.609 | 0.610 |
| log-probability, τ 0.5, learned threshold | 1.25 | 6 / 1 / 6 / 150 | 0.601 | 0.601 | 0.597 | 0.599 | 0.597 | 0.606 | +0.001 | +0.003 | 0.947 | 0.948 | 0.395 | 0.393 | 0.666 | 0.801 | 0.906 | 0.605 | 0.606 |
| log-probability, τ 0.5, learned threshold | 1.5 | 11 / 1 / 11 / 150 | 0.603 | 0.603 | 0.590 | 0.600 | 0.590 | 0.609 | -0.005 | +0.006 | 0.949 | 0.949 | 0.396 | 0.394 | 0.671 | 0.803 | 0.904 | 0.609 | 0.609 |
| log-probability, τ 0.5, learned threshold | 2 | 11 / 1 / 11 / 150 | 0.603 | 0.603 | 0.590 | 0.600 | 0.590 | 0.606 | -0.006 | +0.003 | 0.949 | 0.947 | 0.396 | 0.394 | 0.672 | 0.804 | 0.903 | 0.606 | 0.606 |
| probability, τ 0.1, learned threshold | 0.1 | 143 / 17 / 11 / 150 | 0.569 | 0.617 | 0.605 | 0.594 | 0.591 | 0.607 | +0.002 | +0.003 | 0.949 | 0.950 | 0.394 | 0.394 | 0.664 | 0.798 | 0.900 | 0.568 | 0.607 |
| probability, τ 0.1, learned threshold | 0.25 | 143 / 17 / 9 / 150 | 0.569 | 0.618 | 0.606 | 0.595 | 0.587 | 0.606 | +0.002 | +0.003 | 0.949 | 0.949 | 0.394 | 0.394 | 0.664 | 0.798 | 0.900 | 0.568 | 0.606 |
| probability, τ 0.1, learned threshold | 0.5 | 143 / 17 / 9 / 150 | 0.569 | 0.617 | 0.607 | 0.596 | 0.588 | 0.606 | +0.003 | +0.003 | 0.949 | 0.949 | 0.393 | 0.394 | 0.664 | 0.798 | 0.900 | 0.568 | 0.606 |
| probability, τ 0.1, learned threshold | 0.75 | 143 / 17 / 11 / 150 | 0.568 | 0.618 | 0.607 | 0.595 | 0.590 | 0.605 | +0.004 | +0.002 | 0.949 | 0.949 | 0.393 | 0.394 | 0.664 | 0.798 | 0.900 | 0.567 | 0.605 |
| probability, τ 0.1, learned threshold | 1 | 143 / 17 / 9 / 150 | 0.568 | 0.619 | 0.607 | 0.594 | 0.591 | 0.606 | +0.004 | +0.002 | 0.949 | 0.949 | 0.394 | 0.394 | 0.664 | 0.798 | 0.900 | 0.567 | 0.606 |
| probability, τ 0.1, learned threshold | 1.25 | 143 / 17 / 9 / 150 | 0.567 | 0.620 | 0.607 | 0.595 | 0.592 | 0.608 | +0.003 | +0.004 | 0.949 | 0.949 | 0.394 | 0.394 | 0.664 | 0.798 | 0.900 | 0.567 | 0.608 |
| probability, τ 0.1, learned threshold | 1.5 | 143 / 17 / 9 / 150 | 0.567 | 0.620 | 0.609 | 0.596 | 0.593 | 0.609 | +0.005 | +0.005 | 0.949 | 0.949 | 0.394 | 0.394 | 0.664 | 0.797 | 0.900 | 0.566 | 0.609 |
| probability, τ 0.1, learned threshold | 2 | 112 / 1 / 9 / 150 | 0.566 | 0.615 | 0.609 | 0.599 | 0.592 | 0.608 | +0.006 | +0.005 | 0.950 | 0.949 | 0.393 | 0.394 | 0.666 | 0.796 | 0.899 | 0.566 | 0.608 |
| probability, τ 1, learned threshold | 0.1 | 131 / 17 / 11 / 150 | 0.516 | 0.613 | 0.607 | 0.594 | 0.591 | 0.607 | +0.001 | +0.003 | 0.948 | 0.949 | 0.393 | 0.394 | 0.664 | 0.797 | 0.901 | 0.516 | 0.607 |
| probability, τ 1, learned threshold | 0.25 | 131 / 17 / 11 / 150 | 0.516 | 0.613 | 0.607 | 0.594 | 0.591 | 0.607 | +0.001 | +0.003 | 0.948 | 0.949 | 0.393 | 0.394 | 0.664 | 0.797 | 0.901 | 0.516 | 0.607 |
| probability, τ 1, learned threshold | 0.5 | 131 / 17 / 11 / 150 | 0.516 | 0.613 | 0.607 | 0.594 | 0.591 | 0.607 | +0.001 | +0.003 | 0.948 | 0.949 | 0.393 | 0.394 | 0.664 | 0.797 | 0.901 | 0.516 | 0.607 |
| probability, τ 1, learned threshold | 0.75 | 131 / 17 / 11 / 150 | 0.516 | 0.613 | 0.607 | 0.594 | 0.591 | 0.607 | +0.001 | +0.003 | 0.948 | 0.949 | 0.393 | 0.394 | 0.664 | 0.797 | 0.901 | 0.516 | 0.607 |
| probability, τ 1, learned threshold | 1 | 131 / 17 / 11 / 150 | 0.516 | 0.613 | 0.607 | 0.594 | 0.591 | 0.607 | +0.001 | +0.003 | 0.948 | 0.949 | 0.393 | 0.394 | 0.664 | 0.797 | 0.901 | 0.516 | 0.607 |
| probability, τ 1, learned threshold | 1.25 | 131 / 17 / 11 / 150 | 0.516 | 0.613 | 0.607 | 0.594 | 0.591 | 0.607 | +0.001 | +0.003 | 0.948 | 0.949 | 0.393 | 0.394 | 0.664 | 0.797 | 0.901 | 0.516 | 0.607 |
| probability, τ 1, learned threshold | 1.5 | 131 / 17 / 11 / 150 | 0.516 | 0.613 | 0.607 | 0.594 | 0.591 | 0.607 | +0.001 | +0.003 | 0.948 | 0.949 | 0.393 | 0.394 | 0.664 | 0.797 | 0.901 | 0.516 | 0.607 |
| probability, τ 1, learned threshold | 2 | 122 / 17 / 11 / 150 | 0.516 | 0.614 | 0.606 | 0.594 | 0.591 | 0.607 | +0.001 | +0.003 | 0.948 | 0.949 | 0.392 | 0.394 | 0.665 | 0.797 | 0.901 | 0.516 | 0.607 |
| log-probability, τ 0.5, in-batch quantile | 0.1 | 5 / 56 / 5 / 150 | 0.594 | 0.593 | 0.588 | 0.601 | 0.588 | 0.604 | -0.008 | +0.000 | 0.946 | 0.952 | 0.389 | 0.400 | 0.667 | 0.800 | 0.902 | 0.604 | 0.604 |
| log-probability, τ 0.5, in-batch quantile | 0.25 | 5 / 31 / 5 / 150 | 0.594 | 0.593 | 0.587 | 0.599 | 0.587 | 0.603 | -0.009 | -0.001 | 0.945 | 0.951 | 0.391 | 0.403 | 0.666 | 0.801 | 0.903 | 0.603 | 0.603 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 8 / 32 / 8 / 150 | 0.594 | 0.594 | 0.577 | 0.594 | 0.577 | 0.603 | -0.018 | -0.001 | 0.944 | 0.952 | 0.399 | 0.401 | 0.667 | 0.805 | 0.906 | 0.603 | 0.603 |
| log-probability, τ 0.5, in-batch quantile | 0.75 | 8 / 41 / 8 / 150 | 0.591 | 0.592 | 0.585 | 0.594 | 0.585 | 0.598 | -0.011 | -0.006 | 0.947 | 0.951 | 0.397 | 0.398 | 0.675 | 0.803 | 0.907 | 0.597 | 0.598 |
| log-probability, τ 0.5, in-batch quantile | 1 | 8 / 41 / 8 / 150 | 0.587 | 0.588 | 0.587 | 0.600 | 0.587 | 0.599 | -0.009 | -0.004 | 0.950 | 0.950 | 0.400 | 0.403 | 0.674 | 0.804 | 0.906 | 0.599 | 0.599 |
| log-probability, τ 0.5, in-batch quantile | 1.25 | 5 / 63 / 5 / 150 | 0.591 | 0.591 | 0.593 | 0.590 | 0.593 | 0.593 | -0.003 | -0.010 | 0.946 | 0.948 | 0.395 | 0.399 | 0.664 | 0.804 | 0.901 | 0.593 | 0.593 |
| log-probability, τ 0.5, in-batch quantile | 1.5 | 38 / 64 / 38 / 150 | 0.590 | 0.591 | 0.594 | 0.585 | 0.594 | 0.589 | -0.002 | -0.015 | 0.949 | 0.948 | 0.399 | 0.399 | 0.674 | 0.802 | 0.904 | 0.588 | 0.589 |
| log-probability, τ 0.5, in-batch quantile | 2 | 48 / 74 / 48 / 150 | 0.590 | 0.591 | 0.585 | 0.577 | 0.585 | 0.594 | -0.011 | -0.009 | 0.948 | 0.951 | 0.401 | 0.403 | 0.673 | 0.795 | 0.903 | 0.595 | 0.594 |
| probability, τ 0.1, in-batch quantile | 0.1 | 1 / 56 / 5 / 150 | 0.571 | 0.611 | 0.601 | 0.600 | 0.590 | 0.604 | -0.003 | +0.000 | 0.948 | 0.952 | 0.394 | 0.402 | 0.665 | 0.798 | 0.900 | 0.571 | 0.604 |
| probability, τ 0.1, in-batch quantile | 0.25 | 1 / 63 / 8 / 150 | 0.571 | 0.610 | 0.598 | 0.595 | 0.581 | 0.606 | -0.006 | +0.003 | 0.947 | 0.953 | 0.392 | 0.400 | 0.664 | 0.799 | 0.902 | 0.572 | 0.606 |
| probability, τ 0.1, in-batch quantile | 0.5 | 1 / 63 / 30 / 150 | 0.571 | 0.612 | 0.594 | 0.597 | 0.587 | 0.604 | -0.009 | +0.001 | 0.946 | 0.951 | 0.389 | 0.404 | 0.665 | 0.799 | 0.901 | 0.574 | 0.604 |
| probability, τ 0.1, in-batch quantile | 0.75 | 1 / 63 / 46 / 150 | 0.572 | 0.613 | 0.598 | 0.594 | 0.591 | 0.591 | -0.006 | -0.013 | 0.949 | 0.948 | 0.388 | 0.402 | 0.665 | 0.799 | 0.901 | 0.576 | 0.591 |
| probability, τ 0.1, in-batch quantile | 1 | 1 / 84 / 80 / 150 | 0.572 | 0.607 | 0.592 | 0.588 | 0.588 | 0.583 | -0.012 | -0.020 | 0.948 | 0.948 | 0.393 | 0.405 | 0.665 | 0.799 | 0.899 | 0.578 | 0.583 |
| probability, τ 0.1, in-batch quantile | 1.25 | 1 / 79 / 42 / 150 | 0.572 | 0.609 | 0.593 | 0.582 | 0.584 | 0.588 | -0.011 | -0.016 | 0.946 | 0.952 | 0.390 | 0.403 | 0.665 | 0.798 | 0.903 | 0.580 | 0.588 |
| probability, τ 0.1, in-batch quantile | 1.5 | 1 / 69 / 42 / 150 | 0.572 | 0.604 | 0.597 | 0.580 | 0.591 | 0.580 | -0.006 | -0.024 | 0.949 | 0.946 | 0.389 | 0.406 | 0.668 | 0.799 | 0.903 | 0.581 | 0.580 |
| probability, τ 0.1, in-batch quantile | 2 | 1 / 79 / 89 / 150 | 0.572 | 0.614 | 0.605 | 0.583 | 0.582 | 0.581 | +0.001 | -0.022 | 0.950 | 0.948 | 0.390 | 0.400 | 0.666 | 0.797 | 0.901 | 0.584 | 0.581 |
| probability, τ 1, in-batch quantile | 0.1 | 107 / 56 / 5 / 150 | 0.516 | 0.613 | 0.602 | 0.602 | 0.584 | 0.604 | -0.003 | +0.000 | 0.951 | 0.953 | 0.403 | 0.402 | 0.672 | 0.803 | 0.901 | 0.516 | 0.604 |
| probability, τ 1, in-batch quantile | 0.25 | 107 / 56 / 5 / 150 | 0.516 | 0.613 | 0.603 | 0.604 | 0.588 | 0.604 | -0.002 | +0.000 | 0.951 | 0.952 | 0.402 | 0.402 | 0.671 | 0.802 | 0.901 | 0.516 | 0.604 |
| probability, τ 1, in-batch quantile | 0.5 | 107 / 56 / 5 / 150 | 0.516 | 0.610 | 0.604 | 0.604 | 0.586 | 0.601 | -0.001 | -0.002 | 0.952 | 0.952 | 0.403 | 0.401 | 0.673 | 0.802 | 0.901 | 0.516 | 0.601 |
| probability, τ 1, in-batch quantile | 0.75 | 107 / 56 / 8 / 150 | 0.516 | 0.610 | 0.603 | 0.603 | 0.581 | 0.603 | -0.003 | -0.000 | 0.952 | 0.952 | 0.402 | 0.402 | 0.674 | 0.803 | 0.902 | 0.516 | 0.603 |
| probability, τ 1, in-batch quantile | 1 | 62 / 56 / 56 / 150 | 0.516 | 0.595 | 0.596 | 0.600 | 0.600 | 0.602 | -0.009 | -0.002 | 0.949 | 0.951 | 0.399 | 0.400 | 0.668 | 0.803 | 0.903 | 0.516 | 0.602 |
| probability, τ 1, in-batch quantile | 1.25 | 146 / 56 / 56 / 150 | 0.516 | 0.608 | 0.605 | 0.598 | 0.598 | 0.606 | -0.000 | +0.003 | 0.952 | 0.953 | 0.401 | 0.400 | 0.672 | 0.802 | 0.901 | 0.516 | 0.606 |
| probability, τ 1, in-batch quantile | 1.5 | 39 / 56 / 8 / 150 | 0.516 | 0.606 | 0.605 | 0.599 | 0.592 | 0.605 | -0.001 | +0.001 | 0.950 | 0.952 | 0.391 | 0.400 | 0.670 | 0.799 | 0.901 | 0.516 | 0.605 |
| probability, τ 1, in-batch quantile | 2 | 42 / 63 / 56 / 150 | 0.516 | 0.598 | 0.593 | 0.588 | 0.601 | 0.599 | -0.013 | -0.005 | 0.950 | 0.951 | 0.395 | 0.400 | 0.669 | 0.800 | 0.899 | 0.516 | 0.599 |

## α = 0.1 (target coverage 0.9), per-step MLP, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 14 / 500 | 0.400 | 0.394 | | | | 0.900 [0.892, 0.909] | | 0.482 | | | 0.905 [0.897, 0.914] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 21 | 0.475 | 0.477 | | | +0.083 | 0.904 [0.895, 0.912] | | 0.484 | | +0.002 | 0.906 [0.897, 0.913] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 44 | 0.470 | 0.482 | | | +0.088 | 0.909 [0.901, 0.917] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 0.1 | | 1 | 0.491 | 0.490 | | | +0.096 | 0.908 [0.899, 0.916] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 21 | 0.475 | 0.477 | | | +0.083 | 0.904 [0.895, 0.912] | | | | | |
| log-probability, τ 0.5, learned threshold | 0.1 | 52 | 0.469 | 0.474 | -0.008 [-0.011, -0.004] | -0.003 [-0.006, +0.001] | +0.081 | 0.903 [0.894, 0.911] | 0.1 | 0.487 | +0.002 [+0.001, +0.004] | +0.005 | 0.906 [0.898, 0.915] |
| probability, τ 0.1, learned threshold | 0.5 | 108 | 0.484 | 0.486 | -0.004 [-0.007, -0.001] | +0.009 [+0.006, +0.012] | +0.092 | 0.906 [0.898, 0.914] | 0.1 | 0.487 | +0.002 [+0.000, +0.004] | +0.004 | 0.906 [0.897, 0.914] |
| probability, τ 1, learned threshold | 2 | 32 | 0.471 | 0.477 | +0.000 [-0.003, +0.004] | +0.000 [-0.003, +0.004] | +0.084 | 0.906 [0.897, 0.914] | 1 | 0.487 | +0.003 [+0.001, +0.004] | +0.005 | 0.906 [0.898, 0.915] |
| log-probability, τ 0.5, in-batch quantile | 2 | 88 | 0.438 | 0.451 | -0.031 [-0.035, -0.027] | -0.026 [-0.030, -0.022] | +0.057 | 0.907 [0.899, 0.916] | 2 | 0.453 | -0.032 [-0.035, -0.028] | -0.029 | 0.905 [0.896, 0.913] |
| probability, τ 0.1, in-batch quantile | 2 | 101 | 0.422 | 0.437 | -0.053 [-0.058, -0.047] | -0.040 [-0.045, -0.035] | +0.043 | 0.905 [0.896, 0.914] | 2 | 0.438 | -0.047 [-0.051, -0.042] | -0.045 | 0.904 [0.895, 0.913] |
| probability, τ 1, in-batch quantile | 2 | 30 | 0.459 | 0.471 | -0.006 [-0.010, -0.002] | -0.006 [-0.010, -0.002] | +0.077 | 0.903 [0.894, 0.911] | 2 | 0.472 | -0.012 [-0.014, -0.010] | -0.010 | 0.908 [0.900, 0.917] |

### α = 0.1 (target coverage 0.9), per-step MLP, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 44 / 21 / 44 / 150 | 0.470 | 0.470 | 0.482 | 0.477 | 0.482 | 0.484 | | | 0.909 | 0.906 | 0.371 | 0.373 | 0.662 | 0.801 | 0.904 | | 0.484 |
| control, selected by the validation soft size of probability, τ 0.1 | | 1 / 21 / 44 / 150 | 0.569 | 0.491 | 0.490 | 0.477 | 0.482 | 0.484 | | | 0.908 | 0.906 | 0.374 | 0.373 | 0.668 | 0.801 | 0.905 | | 0.484 |
| control, selected by the validation soft size of probability, τ 1 | | 21 / 21 / 44 / 150 | 0.516 | 0.475 | 0.477 | 0.477 | 0.482 | 0.484 | | | 0.904 | 0.906 | 0.375 | 0.373 | 0.669 | 0.797 | 0.905 | | 0.484 |
| log-probability, τ 0.5, learned threshold | 0.1 | 52 / 39 / 52 / 150 | 0.472 | 0.469 | 0.474 | 0.469 | 0.474 | 0.487 | -0.008 | +0.002 | 0.903 | 0.906 | 0.374 | 0.375 | 0.666 | 0.798 | 0.907 | 0.489 | 0.487 |
| log-probability, τ 0.5, learned threshold | 0.25 | 52 / 39 / 52 / 150 | 0.472 | 0.470 | 0.474 | 0.470 | 0.474 | 0.487 | -0.008 | +0.002 | 0.904 | 0.906 | 0.374 | 0.375 | 0.665 | 0.798 | 0.907 | 0.489 | 0.487 |
| log-probability, τ 0.5, learned threshold | 0.5 | 15 / 39 / 52 / 150 | 0.472 | 0.472 | 0.478 | 0.471 | 0.474 | 0.488 | -0.004 | +0.003 | 0.906 | 0.906 | 0.380 | 0.375 | 0.670 | 0.799 | 0.908 | 0.489 | 0.488 |
| log-probability, τ 0.5, learned threshold | 0.75 | 52 / 39 / 52 / 150 | 0.473 | 0.471 | 0.474 | 0.472 | 0.474 | 0.488 | -0.008 | +0.003 | 0.904 | 0.906 | 0.374 | 0.375 | 0.666 | 0.799 | 0.907 | 0.489 | 0.488 |
| log-probability, τ 0.5, learned threshold | 1 | 52 / 39 / 52 / 150 | 0.474 | 0.472 | 0.475 | 0.473 | 0.475 | 0.488 | -0.007 | +0.004 | 0.904 | 0.907 | 0.374 | 0.374 | 0.667 | 0.798 | 0.907 | 0.490 | 0.488 |
| log-probability, τ 0.5, learned threshold | 1.25 | 7 / 39 / 7 / 150 | 0.475 | 0.474 | 0.475 | 0.473 | 0.475 | 0.489 | -0.007 | +0.005 | 0.902 | 0.906 | 0.376 | 0.374 | 0.668 | 0.801 | 0.905 | 0.491 | 0.489 |
| log-probability, τ 0.5, learned threshold | 1.5 | 7 / 1 / 52 / 150 | 0.476 | 0.474 | 0.475 | 0.488 | 0.476 | 0.489 | -0.007 | +0.005 | 0.902 | 0.906 | 0.376 | 0.374 | 0.669 | 0.801 | 0.904 | 0.491 | 0.489 |
| log-probability, τ 0.5, learned threshold | 2 | 7 / 1 / 7 / 150 | 0.476 | 0.474 | 0.476 | 0.487 | 0.476 | 0.492 | -0.006 | +0.007 | 0.902 | 0.908 | 0.376 | 0.375 | 0.669 | 0.802 | 0.905 | 0.493 | 0.492 |
| probability, τ 0.1, learned threshold | 0.1 | 1 / 39 / 52 / 150 | 0.569 | 0.492 | 0.488 | 0.470 | 0.474 | 0.487 | -0.002 | +0.002 | 0.907 | 0.906 | 0.374 | 0.375 | 0.668 | 0.802 | 0.907 | 0.569 | 0.487 |
| probability, τ 0.1, learned threshold | 0.25 | 1 / 39 / 52 / 150 | 0.569 | 0.492 | 0.489 | 0.470 | 0.475 | 0.487 | -0.001 | +0.002 | 0.907 | 0.906 | 0.374 | 0.375 | 0.668 | 0.802 | 0.907 | 0.569 | 0.487 |
| probability, τ 0.1, learned threshold | 0.5 | 108 / 39 / 52 / 150 | 0.569 | 0.484 | 0.486 | 0.471 | 0.474 | 0.487 | -0.004 | +0.003 | 0.906 | 0.906 | 0.376 | 0.375 | 0.667 | 0.795 | 0.900 | 0.569 | 0.487 |
| probability, τ 0.1, learned threshold | 0.75 | 108 / 39 / 52 / 150 | 0.568 | 0.484 | 0.486 | 0.472 | 0.474 | 0.488 | -0.004 | +0.003 | 0.906 | 0.906 | 0.376 | 0.376 | 0.668 | 0.794 | 0.900 | 0.568 | 0.488 |
| probability, τ 0.1, learned threshold | 1 | 108 / 39 / 52 / 150 | 0.568 | 0.485 | 0.486 | 0.473 | 0.473 | 0.487 | -0.004 | +0.002 | 0.905 | 0.905 | 0.376 | 0.375 | 0.668 | 0.794 | 0.900 | 0.568 | 0.487 |
| probability, τ 0.1, learned threshold | 1.25 | 108 / 32 / 52 / 150 | 0.568 | 0.486 | 0.486 | 0.478 | 0.474 | 0.486 | -0.004 | +0.002 | 0.906 | 0.905 | 0.376 | 0.375 | 0.668 | 0.794 | 0.900 | 0.568 | 0.486 |
| probability, τ 0.1, learned threshold | 1.5 | 108 / 32 / 52 / 150 | 0.568 | 0.488 | 0.486 | 0.479 | 0.474 | 0.486 | -0.004 | +0.002 | 0.906 | 0.905 | 0.376 | 0.375 | 0.668 | 0.794 | 0.900 | 0.567 | 0.486 |
| probability, τ 0.1, learned threshold | 2 | 112 / 32 / 52 / 150 | 0.567 | 0.491 | 0.490 | 0.483 | 0.475 | 0.487 | +0.001 | +0.003 | 0.905 | 0.905 | 0.375 | 0.375 | 0.664 | 0.796 | 0.899 | 0.567 | 0.487 |
| probability, τ 1, learned threshold | 0.1 | 32 / 39 / 52 / 150 | 0.516 | 0.471 | 0.477 | 0.469 | 0.475 | 0.487 | +0.000 | +0.003 | 0.906 | 0.906 | 0.375 | 0.375 | 0.661 | 0.795 | 0.906 | 0.516 | 0.487 |
| probability, τ 1, learned threshold | 0.25 | 32 / 39 / 52 / 150 | 0.516 | 0.471 | 0.477 | 0.469 | 0.475 | 0.487 | +0.000 | +0.003 | 0.906 | 0.906 | 0.375 | 0.375 | 0.661 | 0.795 | 0.906 | 0.516 | 0.487 |
| probability, τ 1, learned threshold | 0.5 | 32 / 39 / 52 / 150 | 0.516 | 0.471 | 0.477 | 0.469 | 0.475 | 0.487 | +0.000 | +0.003 | 0.906 | 0.906 | 0.375 | 0.375 | 0.661 | 0.795 | 0.906 | 0.516 | 0.487 |
| probability, τ 1, learned threshold | 0.75 | 32 / 39 / 52 / 150 | 0.516 | 0.471 | 0.477 | 0.469 | 0.475 | 0.487 | +0.000 | +0.003 | 0.906 | 0.906 | 0.375 | 0.375 | 0.661 | 0.795 | 0.906 | 0.516 | 0.487 |
| probability, τ 1, learned threshold | 1 | 32 / 39 / 52 / 150 | 0.516 | 0.471 | 0.477 | 0.469 | 0.475 | 0.487 | +0.000 | +0.003 | 0.906 | 0.906 | 0.375 | 0.375 | 0.661 | 0.795 | 0.906 | 0.516 | 0.487 |
| probability, τ 1, learned threshold | 1.25 | 32 / 39 / 52 / 150 | 0.516 | 0.471 | 0.477 | 0.469 | 0.475 | 0.487 | +0.000 | +0.003 | 0.906 | 0.906 | 0.375 | 0.375 | 0.661 | 0.795 | 0.906 | 0.516 | 0.487 |
| probability, τ 1, learned threshold | 1.5 | 32 / 39 / 52 / 150 | 0.516 | 0.471 | 0.477 | 0.469 | 0.475 | 0.487 | +0.000 | +0.003 | 0.906 | 0.906 | 0.375 | 0.375 | 0.661 | 0.795 | 0.906 | 0.516 | 0.487 |
| probability, τ 1, learned threshold | 2 | 32 / 39 / 52 / 150 | 0.516 | 0.471 | 0.477 | 0.469 | 0.475 | 0.487 | +0.000 | +0.002 | 0.906 | 0.906 | 0.375 | 0.375 | 0.661 | 0.795 | 0.906 | 0.516 | 0.487 |
| log-probability, τ 0.5, in-batch quantile | 0.1 | 30 / 42 / 30 / 150 | 0.466 | 0.463 | 0.474 | 0.472 | 0.474 | 0.479 | -0.008 | -0.005 | 0.903 | 0.908 | 0.381 | 0.373 | 0.665 | 0.800 | 0.908 | 0.481 | 0.479 |
| log-probability, τ 0.5, in-batch quantile | 0.25 | 30 / 42 / 30 / 150 | 0.464 | 0.460 | 0.474 | 0.473 | 0.474 | 0.475 | -0.008 | -0.009 | 0.904 | 0.908 | 0.386 | 0.374 | 0.667 | 0.798 | 0.910 | 0.477 | 0.475 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 20 / 56 / 20 / 150 | 0.461 | 0.459 | 0.475 | 0.471 | 0.475 | 0.474 | -0.007 | -0.011 | 0.904 | 0.904 | 0.375 | 0.373 | 0.669 | 0.800 | 0.909 | 0.476 | 0.474 |
| log-probability, τ 0.5, in-batch quantile | 0.75 | 49 / 39 / 49 / 150 | 0.457 | 0.454 | 0.468 | 0.468 | 0.468 | 0.469 | -0.014 | -0.015 | 0.906 | 0.904 | 0.378 | 0.377 | 0.672 | 0.802 | 0.908 | 0.472 | 0.469 |
| log-probability, τ 0.5, in-batch quantile | 1 | 9 / 44 / 9 / 150 | 0.460 | 0.458 | 0.474 | 0.463 | 0.474 | 0.469 | -0.008 | -0.016 | 0.907 | 0.905 | 0.379 | 0.384 | 0.670 | 0.801 | 0.911 | 0.471 | 0.469 |
| log-probability, τ 0.5, in-batch quantile | 1.25 | 85 / 67 / 85 / 150 | 0.453 | 0.450 | 0.455 | 0.460 | 0.455 | 0.465 | -0.027 | -0.019 | 0.904 | 0.908 | 0.389 | 0.385 | 0.678 | 0.809 | 0.908 | 0.468 | 0.465 |
| log-probability, τ 0.5, in-batch quantile | 1.5 | 64 / 77 / 64 / 150 | 0.447 | 0.444 | 0.462 | 0.454 | 0.462 | 0.461 | -0.020 | -0.023 | 0.909 | 0.906 | 0.385 | 0.386 | 0.676 | 0.806 | 0.913 | 0.464 | 0.461 |
| log-probability, τ 0.5, in-batch quantile | 2 | 88 / 77 / 88 / 150 | 0.442 | 0.438 | 0.451 | 0.448 | 0.451 | 0.453 | -0.031 | -0.032 | 0.907 | 0.905 | 0.395 | 0.389 | 0.679 | 0.805 | 0.911 | 0.456 | 0.453 |
| probability, τ 0.1, in-batch quantile | 0.1 | 1 / 42 / 30 / 150 | 0.569 | 0.492 | 0.496 | 0.470 | 0.473 | 0.476 | +0.006 | -0.009 | 0.908 | 0.907 | 0.371 | 0.375 | 0.667 | 0.797 | 0.904 | 0.571 | 0.476 |
| probability, τ 0.1, in-batch quantile | 0.25 | 1 / 47 / 42 / 150 | 0.569 | 0.490 | 0.492 | 0.461 | 0.467 | 0.470 | +0.003 | -0.014 | 0.907 | 0.906 | 0.373 | 0.372 | 0.666 | 0.796 | 0.905 | 0.571 | 0.470 |
| probability, τ 0.1, in-batch quantile | 0.5 | 1 / 77 / 75 / 150 | 0.569 | 0.488 | 0.491 | 0.455 | 0.454 | 0.460 | +0.001 | -0.024 | 0.909 | 0.904 | 0.379 | 0.377 | 0.668 | 0.798 | 0.908 | 0.572 | 0.460 |
| probability, τ 0.1, in-batch quantile | 0.75 | 1 / 57 / 64 / 150 | 0.569 | 0.491 | 0.490 | 0.454 | 0.455 | 0.455 | -0.000 | -0.030 | 0.905 | 0.904 | 0.375 | 0.384 | 0.666 | 0.799 | 0.904 | 0.573 | 0.455 |
| probability, τ 0.1, in-batch quantile | 1 | 1 / 56 / 67 / 150 | 0.570 | 0.492 | 0.492 | 0.461 | 0.445 | 0.451 | +0.002 | -0.034 | 0.908 | 0.906 | 0.373 | 0.386 | 0.664 | 0.796 | 0.904 | 0.573 | 0.451 |
| probability, τ 0.1, in-batch quantile | 1.25 | 1 / 83 / 55 / 150 | 0.570 | 0.495 | 0.488 | 0.447 | 0.443 | 0.450 | -0.001 | -0.035 | 0.907 | 0.903 | 0.373 | 0.386 | 0.666 | 0.798 | 0.903 | 0.573 | 0.450 |
| probability, τ 0.1, in-batch quantile | 1.5 | 1 / 80 / 102 / 150 | 0.570 | 0.483 | 0.489 | 0.449 | 0.446 | 0.450 | -0.001 | -0.035 | 0.906 | 0.908 | 0.368 | 0.391 | 0.664 | 0.794 | 0.902 | 0.573 | 0.450 |
| probability, τ 0.1, in-batch quantile | 2 | 101 / 80 / 101 / 150 | 0.569 | 0.422 | 0.437 | 0.442 | 0.437 | 0.438 | -0.053 | -0.047 | 0.905 | 0.904 | 0.393 | 0.389 | 0.681 | 0.816 | 0.913 | 0.572 | 0.438 |
| probability, τ 1, in-batch quantile | 0.1 | 49 / 42 / 30 / 150 | 0.515 | 0.467 | 0.471 | 0.473 | 0.472 | 0.478 | -0.006 | -0.006 | 0.902 | 0.907 | 0.377 | 0.372 | 0.668 | 0.800 | 0.905 | 0.516 | 0.478 |
| probability, τ 1, in-batch quantile | 0.25 | 30 / 42 / 30 / 150 | 0.515 | 0.463 | 0.471 | 0.471 | 0.471 | 0.477 | -0.006 | -0.007 | 0.901 | 0.907 | 0.381 | 0.373 | 0.666 | 0.800 | 0.909 | 0.516 | 0.477 |
| probability, τ 1, in-batch quantile | 0.5 | 30 / 42 / 30 / 150 | 0.515 | 0.461 | 0.469 | 0.474 | 0.469 | 0.476 | -0.008 | -0.008 | 0.900 | 0.906 | 0.382 | 0.375 | 0.664 | 0.800 | 0.908 | 0.516 | 0.476 |
| probability, τ 1, in-batch quantile | 0.75 | 49 / 42 / 47 / 150 | 0.515 | 0.466 | 0.469 | 0.471 | 0.464 | 0.477 | -0.008 | -0.008 | 0.903 | 0.906 | 0.378 | 0.374 | 0.670 | 0.800 | 0.909 | 0.516 | 0.477 |
| probability, τ 1, in-batch quantile | 1 | 49 / 49 / 30 / 150 | 0.515 | 0.463 | 0.471 | 0.471 | 0.475 | 0.475 | -0.006 | -0.009 | 0.903 | 0.906 | 0.377 | 0.375 | 0.668 | 0.799 | 0.905 | 0.516 | 0.475 |
| probability, τ 1, in-batch quantile | 1.25 | 49 / 42 / 49 / 150 | 0.515 | 0.459 | 0.468 | 0.465 | 0.468 | 0.472 | -0.010 | -0.013 | 0.904 | 0.906 | 0.379 | 0.377 | 0.673 | 0.799 | 0.907 | 0.516 | 0.472 |
| probability, τ 1, in-batch quantile | 1.5 | 42 / 42 / 47 / 150 | 0.515 | 0.461 | 0.466 | 0.466 | 0.464 | 0.474 | -0.011 | -0.010 | 0.902 | 0.906 | 0.381 | 0.377 | 0.668 | 0.800 | 0.906 | 0.516 | 0.474 |
| probability, τ 1, in-batch quantile | 2 | 30 / 42 / 41 / 150 | 0.515 | 0.459 | 0.471 | 0.467 | 0.463 | 0.472 | -0.006 | -0.012 | 0.903 | 0.908 | 0.381 | 0.376 | 0.662 | 0.795 | 0.906 | 0.516 | 0.472 |

## α = 0.1 (target coverage 0.9), 1-layer Transformer, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 17 / 500 | 0.400 | 0.381 | | | | 0.898 [0.889, 0.907] | | 0.451 | | | 0.896 [0.887, 0.905] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 15 | 0.452 | 0.445 | | | +0.064 | 0.893 [0.884, 0.902] | | 0.452 | | +0.001 | 0.894 [0.884, 0.902] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 11 | 0.446 | 0.448 | | | +0.067 | 0.896 [0.886, 0.904] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 0.1 | | 137 | 0.456 | 0.452 | | | +0.071 | 0.895 [0.885, 0.903] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 19 | 0.454 | 0.450 | | | +0.069 | 0.897 [0.888, 0.905] | | | | | |
| log-probability, τ 0.5, learned threshold | 0.1 | 23 | 0.449 | 0.452 | +0.004 [+0.001, +0.006] | +0.007 [+0.004, +0.009] | +0.071 | 0.896 [0.887, 0.905] | 0.1 | 0.452 | -0.000 [-0.002, +0.002] | +0.001 | 0.896 [0.887, 0.904] |
| probability, τ 0.1, learned threshold | 0.75 | 143 | 0.461 | 0.454 | +0.002 [+0.000, +0.004] | +0.009 [+0.006, +0.012] | +0.073 | 0.896 [0.887, 0.904] | 0.1 | 0.452 | +0.000 [-0.002, +0.002] | +0.001 | 0.897 [0.888, 0.905] |
| probability, τ 1, learned threshold | 1.25 | 23 | 0.449 | 0.453 | +0.002 [-0.000, +0.005] | +0.007 [+0.004, +0.010] | +0.071 | 0.896 [0.887, 0.905] | 2 | 0.452 | +0.000 [-0.001, +0.002] | +0.001 | 0.897 [0.888, 0.905] |
| log-probability, τ 0.5, in-batch quantile | 1.5 | 47 | 0.442 | 0.443 | -0.005 [-0.008, -0.002] | -0.002 [-0.005, +0.001] | +0.062 | 0.894 [0.884, 0.903] | 2 | 0.443 | -0.009 [-0.011, -0.006] | -0.008 | 0.893 [0.884, 0.901] |
| probability, τ 0.1, in-batch quantile | 1.5 | 1 | 0.454 | 0.448 | -0.004 [-0.007, -0.002] | +0.002 [-0.000, +0.005] | +0.066 | 0.895 [0.886, 0.904] | 2 | 0.444 | -0.008 [-0.012, -0.004] | -0.007 | 0.902 [0.893, 0.911] |
| probability, τ 1, in-batch quantile | 1.25 | 40 | 0.446 | 0.447 | -0.004 [-0.007, -0.001] | +0.001 [-0.002, +0.004] | +0.065 | 0.898 [0.889, 0.906] | 1 | 0.446 | -0.006 [-0.008, -0.004] | -0.005 | 0.895 [0.887, 0.904] |

### α = 0.1 (target coverage 0.9), 1-layer Transformer, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 11 / 15 / 11 / 150 | 0.448 | 0.446 | 0.448 | 0.445 | 0.448 | 0.452 | | | 0.896 | 0.894 | 0.396 | 0.393 | 0.669 | 0.804 | 0.907 | | 0.452 |
| control, selected by the validation soft size of probability, τ 0.1 | | 137 / 15 / 11 / 150 | 0.568 | 0.456 | 0.452 | 0.445 | 0.448 | 0.452 | | | 0.895 | 0.894 | 0.392 | 0.393 | 0.665 | 0.801 | 0.901 | | 0.452 |
| control, selected by the validation soft size of probability, τ 1 | | 19 / 15 / 11 / 150 | 0.516 | 0.454 | 0.450 | 0.445 | 0.448 | 0.452 | | | 0.897 | 0.894 | 0.394 | 0.393 | 0.669 | 0.802 | 0.903 | | 0.452 |
| log-probability, τ 0.5, learned threshold | 0.1 | 23 / 17 / 23 / 150 | 0.450 | 0.449 | 0.452 | 0.447 | 0.452 | 0.452 | +0.004 | -0.000 | 0.896 | 0.896 | 0.395 | 0.394 | 0.668 | 0.801 | 0.903 | 0.454 | 0.452 |
| log-probability, τ 0.5, learned threshold | 0.25 | 23 / 17 / 14 / 150 | 0.450 | 0.449 | 0.452 | 0.447 | 0.446 | 0.453 | +0.003 | +0.001 | 0.896 | 0.896 | 0.395 | 0.394 | 0.668 | 0.801 | 0.903 | 0.455 | 0.453 |
| log-probability, τ 0.5, learned threshold | 0.5 | 23 / 17 / 23 / 150 | 0.451 | 0.450 | 0.452 | 0.446 | 0.452 | 0.453 | +0.003 | +0.001 | 0.897 | 0.896 | 0.394 | 0.394 | 0.668 | 0.801 | 0.903 | 0.456 | 0.453 |
| log-probability, τ 0.5, learned threshold | 0.75 | 23 / 17 / 14 / 150 | 0.451 | 0.450 | 0.451 | 0.446 | 0.447 | 0.455 | +0.003 | +0.003 | 0.896 | 0.896 | 0.394 | 0.395 | 0.668 | 0.801 | 0.903 | 0.457 | 0.455 |
| log-probability, τ 0.5, learned threshold | 1 | 23 / 17 / 23 / 150 | 0.452 | 0.451 | 0.451 | 0.446 | 0.451 | 0.455 | +0.002 | +0.003 | 0.896 | 0.896 | 0.394 | 0.394 | 0.668 | 0.801 | 0.903 | 0.458 | 0.455 |
| log-probability, τ 0.5, learned threshold | 1.25 | 9 / 1 / 9 / 150 | 0.452 | 0.450 | 0.453 | 0.449 | 0.453 | 0.456 | +0.005 | +0.004 | 0.897 | 0.896 | 0.400 | 0.394 | 0.670 | 0.800 | 0.903 | 0.458 | 0.456 |
| log-probability, τ 0.5, learned threshold | 1.5 | 9 / 1 / 9 / 150 | 0.452 | 0.450 | 0.454 | 0.449 | 0.454 | 0.456 | +0.005 | +0.004 | 0.897 | 0.895 | 0.400 | 0.394 | 0.671 | 0.800 | 0.903 | 0.458 | 0.456 |
| log-probability, τ 0.5, learned threshold | 2 | 9 / 1 / 9 / 150 | 0.452 | 0.450 | 0.454 | 0.450 | 0.454 | 0.457 | +0.006 | +0.005 | 0.897 | 0.895 | 0.399 | 0.394 | 0.670 | 0.801 | 0.903 | 0.459 | 0.457 |
| probability, τ 0.1, learned threshold | 0.1 | 150 / 17 / 23 / 150 | 0.568 | 0.462 | 0.452 | 0.447 | 0.452 | 0.452 | -0.000 | +0.000 | 0.897 | 0.897 | 0.394 | 0.394 | 0.664 | 0.799 | 0.900 | 0.567 | 0.452 |
| probability, τ 0.1, learned threshold | 0.25 | 142 / 17 / 23 / 150 | 0.568 | 0.462 | 0.454 | 0.447 | 0.452 | 0.452 | +0.002 | +0.000 | 0.897 | 0.897 | 0.394 | 0.394 | 0.665 | 0.798 | 0.900 | 0.567 | 0.452 |
| probability, τ 0.1, learned threshold | 0.5 | 143 / 17 / 23 / 150 | 0.567 | 0.462 | 0.454 | 0.446 | 0.452 | 0.453 | +0.002 | +0.001 | 0.896 | 0.896 | 0.393 | 0.394 | 0.664 | 0.798 | 0.900 | 0.567 | 0.453 |
| probability, τ 0.1, learned threshold | 0.75 | 143 / 17 / 23 / 150 | 0.567 | 0.461 | 0.454 | 0.447 | 0.452 | 0.453 | +0.002 | +0.001 | 0.896 | 0.896 | 0.394 | 0.394 | 0.664 | 0.798 | 0.900 | 0.566 | 0.453 |
| probability, τ 0.1, learned threshold | 1 | 143 / 17 / 14 / 150 | 0.567 | 0.462 | 0.455 | 0.445 | 0.446 | 0.453 | +0.003 | +0.001 | 0.896 | 0.896 | 0.394 | 0.394 | 0.664 | 0.798 | 0.899 | 0.566 | 0.453 |
| probability, τ 0.1, learned threshold | 1.25 | 139 / 17 / 23 / 150 | 0.567 | 0.461 | 0.456 | 0.446 | 0.451 | 0.454 | +0.004 | +0.002 | 0.896 | 0.896 | 0.393 | 0.395 | 0.665 | 0.798 | 0.899 | 0.566 | 0.454 |
| probability, τ 0.1, learned threshold | 1.5 | 143 / 17 / 23 / 150 | 0.566 | 0.465 | 0.456 | 0.447 | 0.451 | 0.455 | +0.003 | +0.003 | 0.896 | 0.896 | 0.394 | 0.395 | 0.664 | 0.797 | 0.899 | 0.565 | 0.455 |
| probability, τ 0.1, learned threshold | 2 | 112 / 1 / 9 / 150 | 0.566 | 0.466 | 0.457 | 0.450 | 0.453 | 0.455 | +0.005 | +0.003 | 0.896 | 0.896 | 0.394 | 0.395 | 0.666 | 0.797 | 0.899 | 0.565 | 0.455 |
| probability, τ 1, learned threshold | 0.1 | 23 / 17 / 23 / 150 | 0.516 | 0.449 | 0.453 | 0.448 | 0.453 | 0.452 | +0.002 | +0.000 | 0.896 | 0.897 | 0.395 | 0.394 | 0.668 | 0.801 | 0.903 | 0.516 | 0.452 |
| probability, τ 1, learned threshold | 0.25 | 23 / 17 / 23 / 150 | 0.516 | 0.449 | 0.453 | 0.448 | 0.453 | 0.452 | +0.002 | +0.000 | 0.896 | 0.897 | 0.395 | 0.394 | 0.668 | 0.801 | 0.903 | 0.516 | 0.452 |
| probability, τ 1, learned threshold | 0.5 | 23 / 17 / 23 / 150 | 0.516 | 0.449 | 0.453 | 0.448 | 0.453 | 0.452 | +0.002 | +0.000 | 0.896 | 0.897 | 0.395 | 0.394 | 0.668 | 0.801 | 0.903 | 0.516 | 0.452 |
| probability, τ 1, learned threshold | 0.75 | 23 / 17 / 23 / 150 | 0.516 | 0.449 | 0.453 | 0.448 | 0.453 | 0.452 | +0.002 | +0.000 | 0.896 | 0.897 | 0.395 | 0.394 | 0.668 | 0.801 | 0.903 | 0.516 | 0.452 |
| probability, τ 1, learned threshold | 1 | 23 / 17 / 23 / 150 | 0.516 | 0.449 | 0.453 | 0.448 | 0.453 | 0.452 | +0.002 | +0.000 | 0.896 | 0.897 | 0.395 | 0.394 | 0.668 | 0.801 | 0.903 | 0.516 | 0.452 |
| probability, τ 1, learned threshold | 1.25 | 23 / 17 / 23 / 150 | 0.516 | 0.449 | 0.453 | 0.448 | 0.453 | 0.452 | +0.002 | +0.000 | 0.896 | 0.897 | 0.395 | 0.394 | 0.668 | 0.801 | 0.903 | 0.516 | 0.452 |
| probability, τ 1, learned threshold | 1.5 | 23 / 17 / 23 / 150 | 0.516 | 0.449 | 0.453 | 0.448 | 0.453 | 0.452 | +0.002 | +0.000 | 0.896 | 0.897 | 0.395 | 0.394 | 0.668 | 0.801 | 0.903 | 0.516 | 0.452 |
| probability, τ 1, learned threshold | 2 | 23 / 17 / 23 / 150 | 0.516 | 0.449 | 0.453 | 0.448 | 0.453 | 0.452 | +0.002 | +0.000 | 0.896 | 0.897 | 0.395 | 0.394 | 0.668 | 0.801 | 0.903 | 0.516 | 0.452 |
| log-probability, τ 0.5, in-batch quantile | 0.1 | 8 / 56 / 40 / 150 | 0.448 | 0.446 | 0.445 | 0.449 | 0.446 | 0.454 | -0.004 | +0.002 | 0.896 | 0.897 | 0.401 | 0.400 | 0.669 | 0.802 | 0.907 | 0.456 | 0.454 |
| log-probability, τ 0.5, in-batch quantile | 0.25 | 40 / 56 / 40 / 150 | 0.447 | 0.444 | 0.450 | 0.449 | 0.450 | 0.453 | +0.001 | +0.001 | 0.896 | 0.897 | 0.393 | 0.399 | 0.672 | 0.804 | 0.902 | 0.456 | 0.453 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 42 / 32 / 42 / 150 | 0.447 | 0.445 | 0.458 | 0.453 | 0.458 | 0.453 | +0.010 | +0.001 | 0.900 | 0.896 | 0.397 | 0.399 | 0.663 | 0.796 | 0.900 | 0.456 | 0.453 |
| log-probability, τ 0.5, in-batch quantile | 0.75 | 40 / 56 / 40 / 150 | 0.449 | 0.447 | 0.447 | 0.446 | 0.447 | 0.451 | -0.002 | -0.001 | 0.897 | 0.897 | 0.392 | 0.401 | 0.670 | 0.800 | 0.900 | 0.453 | 0.451 |
| log-probability, τ 0.5, in-batch quantile | 1 | 55 / 31 / 31 / 150 | 0.449 | 0.448 | 0.441 | 0.447 | 0.447 | 0.448 | -0.008 | -0.004 | 0.896 | 0.895 | 0.396 | 0.399 | 0.667 | 0.799 | 0.905 | 0.451 | 0.448 |
| log-probability, τ 0.5, in-batch quantile | 1.25 | 18 / 64 / 18 / 150 | 0.447 | 0.445 | 0.448 | 0.450 | 0.448 | 0.451 | -0.000 | -0.001 | 0.897 | 0.895 | 0.398 | 0.403 | 0.670 | 0.806 | 0.901 | 0.454 | 0.451 |
| log-probability, τ 0.5, in-batch quantile | 1.5 | 47 / 40 / 47 / 150 | 0.445 | 0.442 | 0.443 | 0.451 | 0.443 | 0.447 | -0.005 | -0.005 | 0.894 | 0.895 | 0.399 | 0.400 | 0.670 | 0.804 | 0.907 | 0.449 | 0.447 |
| log-probability, τ 0.5, in-batch quantile | 2 | 50 / 55 / 50 / 150 | 0.448 | 0.446 | 0.439 | 0.437 | 0.439 | 0.443 | -0.010 | -0.009 | 0.890 | 0.893 | 0.394 | 0.403 | 0.669 | 0.800 | 0.903 | 0.446 | 0.443 |
| probability, τ 0.1, in-batch quantile | 0.1 | 1 / 56 / 8 / 150 | 0.569 | 0.461 | 0.453 | 0.443 | 0.448 | 0.451 | +0.000 | -0.001 | 0.898 | 0.896 | 0.396 | 0.401 | 0.664 | 0.797 | 0.899 | 0.569 | 0.451 |
| probability, τ 0.1, in-batch quantile | 0.25 | 1 / 56 / 43 / 150 | 0.569 | 0.458 | 0.452 | 0.448 | 0.448 | 0.442 | +0.000 | -0.010 | 0.896 | 0.893 | 0.395 | 0.398 | 0.667 | 0.800 | 0.900 | 0.570 | 0.442 |
| probability, τ 0.1, in-batch quantile | 0.5 | 1 / 56 / 99 / 150 | 0.570 | 0.459 | 0.448 | 0.445 | 0.440 | 0.442 | -0.005 | -0.010 | 0.895 | 0.897 | 0.394 | 0.399 | 0.666 | 0.798 | 0.900 | 0.571 | 0.442 |
| probability, τ 0.1, in-batch quantile | 0.75 | 1 / 60 / 85 / 150 | 0.570 | 0.461 | 0.444 | 0.444 | 0.441 | 0.443 | -0.008 | -0.009 | 0.895 | 0.900 | 0.393 | 0.404 | 0.662 | 0.799 | 0.900 | 0.573 | 0.443 |
| probability, τ 0.1, in-batch quantile | 1 | 1 / 83 / 95 / 150 | 0.570 | 0.462 | 0.452 | 0.440 | 0.442 | 0.444 | -0.000 | -0.008 | 0.898 | 0.900 | 0.393 | 0.403 | 0.665 | 0.798 | 0.900 | 0.574 | 0.444 |
| probability, τ 0.1, in-batch quantile | 1.25 | 1 / 84 / 54 / 150 | 0.569 | 0.460 | 0.451 | 0.445 | 0.443 | 0.441 | -0.001 | -0.011 | 0.897 | 0.897 | 0.396 | 0.402 | 0.668 | 0.796 | 0.901 | 0.574 | 0.441 |
| probability, τ 0.1, in-batch quantile | 1.5 | 1 / 82 / 98 / 150 | 0.569 | 0.454 | 0.448 | 0.435 | 0.435 | 0.433 | -0.004 | -0.019 | 0.895 | 0.896 | 0.392 | 0.403 | 0.669 | 0.800 | 0.902 | 0.574 | 0.433 |
| probability, τ 0.1, in-batch quantile | 2 | 1 / 70 / 149 / 150 | 0.570 | 0.462 | 0.459 | 0.440 | 0.444 | 0.444 | +0.007 | -0.008 | 0.898 | 0.902 | 0.397 | 0.404 | 0.668 | 0.797 | 0.902 | 0.576 | 0.444 |
| probability, τ 1, in-batch quantile | 0.1 | 32 / 56 / 8 / 150 | 0.516 | 0.447 | 0.453 | 0.449 | 0.443 | 0.454 | +0.002 | +0.002 | 0.898 | 0.897 | 0.396 | 0.402 | 0.668 | 0.807 | 0.905 | 0.516 | 0.454 |
| probability, τ 1, in-batch quantile | 0.25 | 32 / 56 / 8 / 150 | 0.516 | 0.448 | 0.450 | 0.447 | 0.446 | 0.456 | -0.000 | +0.004 | 0.896 | 0.898 | 0.395 | 0.400 | 0.667 | 0.807 | 0.904 | 0.516 | 0.456 |
| probability, τ 1, in-batch quantile | 0.5 | 29 / 56 / 8 / 150 | 0.516 | 0.448 | 0.447 | 0.448 | 0.444 | 0.448 | -0.003 | -0.004 | 0.896 | 0.894 | 0.397 | 0.400 | 0.666 | 0.796 | 0.902 | 0.516 | 0.448 |
| probability, τ 1, in-batch quantile | 0.75 | 56 / 56 / 8 / 150 | 0.516 | 0.447 | 0.446 | 0.446 | 0.441 | 0.451 | -0.004 | -0.001 | 0.896 | 0.898 | 0.397 | 0.399 | 0.666 | 0.800 | 0.903 | 0.516 | 0.451 |
| probability, τ 1, in-batch quantile | 1 | 43 / 56 / 8 / 150 | 0.516 | 0.447 | 0.450 | 0.446 | 0.444 | 0.446 | -0.000 | -0.006 | 0.898 | 0.895 | 0.397 | 0.402 | 0.671 | 0.801 | 0.905 | 0.516 | 0.446 |
| probability, τ 1, in-batch quantile | 1.25 | 40 / 56 / 38 / 150 | 0.516 | 0.446 | 0.447 | 0.451 | 0.449 | 0.447 | -0.004 | -0.005 | 0.898 | 0.895 | 0.395 | 0.399 | 0.665 | 0.805 | 0.902 | 0.516 | 0.447 |
| probability, τ 1, in-batch quantile | 1.5 | 56 / 56 / 56 / 150 | 0.516 | 0.446 | 0.452 | 0.452 | 0.452 | 0.446 | +0.002 | -0.006 | 0.902 | 0.895 | 0.402 | 0.399 | 0.664 | 0.802 | 0.904 | 0.516 | 0.446 |
| probability, τ 1, in-batch quantile | 2 | 46 / 63 / 52 / 150 | 0.516 | 0.447 | 0.450 | 0.453 | 0.446 | 0.443 | -0.000 | -0.009 | 0.899 | 0.893 | 0.394 | 0.398 | 0.670 | 0.798 | 0.903 | 0.516 | 0.443 |

## α = 0.2 (target coverage 0.8), per-step MLP, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 14 / 500 | 0.256 | 0.250 | | | | 0.801 [0.790, 0.813] | | 0.317 | | | 0.799 [0.787, 0.812] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 21 | 0.315 | 0.311 | | | +0.061 | 0.800 [0.788, 0.812] | | 0.316 | | -0.001 | 0.800 [0.788, 0.812] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 9 | 0.305 | 0.310 | | | +0.060 | 0.802 [0.791, 0.814] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 0.1 | | 9 | 0.305 | 0.310 | | | +0.060 | 0.802 [0.791, 0.814] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 32 | 0.312 | 0.315 | | | +0.065 | 0.806 [0.794, 0.818] | | | | | |
| log-probability, τ 0.5, learned threshold | 0.1 | 30 | 0.306 | 0.313 | +0.003 [+0.001, +0.006] | +0.002 [-0.000, +0.005] | +0.064 | 0.803 [0.791, 0.814] | 0.75 | 0.321 | +0.004 [+0.003, +0.006] | +0.004 | 0.803 [0.791, 0.814] |
| probability, τ 0.1, learned threshold | 0.1 | 29 | 0.308 | 0.310 | +0.000 [-0.002, +0.003] | -0.001 [-0.003, +0.002] | +0.060 | 0.803 [0.791, 0.815] | 0.75 | 0.320 | +0.004 [+0.002, +0.005] | +0.003 | 0.803 [0.791, 0.814] |
| probability, τ 1, learned threshold | 0.1 | 32 | 0.313 | 0.317 | +0.002 [-0.001, +0.004] | +0.006 [+0.003, +0.009] | +0.067 | 0.803 [0.791, 0.815] | 2 | 0.320 | +0.004 [+0.002, +0.005] | +0.003 | 0.803 [0.792, 0.815] |
| log-probability, τ 0.5, in-batch quantile | 2 | 57 | 0.299 | 0.296 | -0.014 [-0.017, -0.011] | -0.015 [-0.018, -0.012] | +0.046 | 0.792 [0.780, 0.804] | 2 | 0.308 | -0.008 [-0.010, -0.006] | -0.009 | 0.804 [0.792, 0.816] |
| probability, τ 0.1, in-batch quantile | 0.75 | 42 | 0.288 | 0.294 | -0.016 [-0.020, -0.013] | -0.017 [-0.021, -0.014] | +0.044 | 0.802 [0.789, 0.814] | 2 | 0.281 | -0.035 [-0.039, -0.031] | -0.036 | 0.797 [0.785, 0.810] |
| probability, τ 1, in-batch quantile | 1.5 | 74 | 0.301 | 0.311 | -0.004 [-0.008, -0.001] | -0.000 [-0.004, +0.004] | +0.061 | 0.805 [0.794, 0.818] | 2 | 0.307 | -0.009 [-0.011, -0.007] | -0.009 | 0.804 [0.791, 0.816] |

### α = 0.2 (target coverage 0.8), per-step MLP, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 9 / 21 / 9 / 150 | 0.312 | 0.305 | 0.310 | 0.311 | 0.310 | 0.316 | | | 0.802 | 0.800 | 0.379 | 0.373 | 0.668 | 0.802 | 0.908 | | 0.316 |
| control, selected by the validation soft size of probability, τ 0.1 | | 9 / 21 / 9 / 150 | 0.552 | 0.305 | 0.310 | 0.311 | 0.310 | 0.316 | | | 0.802 | 0.800 | 0.379 | 0.373 | 0.668 | 0.802 | 0.908 | | 0.316 |
| control, selected by the validation soft size of probability, τ 1 | | 32 / 21 / 9 / 150 | 0.514 | 0.312 | 0.315 | 0.311 | 0.310 | 0.316 | | | 0.806 | 0.800 | 0.375 | 0.373 | 0.667 | 0.802 | 0.908 | | 0.316 |
| log-probability, τ 0.5, learned threshold | 0.1 | 30 / 39 / 30 / 150 | 0.312 | 0.306 | 0.313 | 0.314 | 0.313 | 0.320 | +0.003 | +0.004 | 0.803 | 0.804 | 0.381 | 0.375 | 0.667 | 0.800 | 0.908 | 0.325 | 0.320 |
| log-probability, τ 0.5, learned threshold | 0.25 | 30 / 39 / 30 / 150 | 0.314 | 0.307 | 0.314 | 0.314 | 0.314 | 0.320 | +0.004 | +0.004 | 0.803 | 0.804 | 0.381 | 0.375 | 0.667 | 0.800 | 0.908 | 0.325 | 0.320 |
| log-probability, τ 0.5, learned threshold | 0.5 | 30 / 39 / 30 / 150 | 0.315 | 0.308 | 0.315 | 0.314 | 0.315 | 0.320 | +0.005 | +0.004 | 0.803 | 0.804 | 0.382 | 0.375 | 0.667 | 0.800 | 0.908 | 0.326 | 0.320 |
| log-probability, τ 0.5, learned threshold | 0.75 | 30 / 32 / 30 / 150 | 0.315 | 0.309 | 0.316 | 0.318 | 0.316 | 0.321 | +0.006 | +0.004 | 0.804 | 0.803 | 0.383 | 0.375 | 0.668 | 0.800 | 0.909 | 0.326 | 0.321 |
| log-probability, τ 0.5, learned threshold | 1 | 30 / 32 / 30 / 150 | 0.315 | 0.309 | 0.316 | 0.318 | 0.316 | 0.321 | +0.006 | +0.005 | 0.804 | 0.804 | 0.383 | 0.375 | 0.668 | 0.800 | 0.910 | 0.327 | 0.321 |
| log-probability, τ 0.5, learned threshold | 1.25 | 30 / 32 / 30 / 150 | 0.316 | 0.310 | 0.317 | 0.319 | 0.317 | 0.322 | +0.007 | +0.006 | 0.803 | 0.804 | 0.383 | 0.375 | 0.668 | 0.800 | 0.910 | 0.328 | 0.322 |
| log-probability, τ 0.5, learned threshold | 1.5 | 11 / 32 / 11 / 150 | 0.317 | 0.311 | 0.317 | 0.320 | 0.317 | 0.323 | +0.007 | +0.007 | 0.805 | 0.804 | 0.382 | 0.375 | 0.674 | 0.804 | 0.909 | 0.328 | 0.323 |
| log-probability, τ 0.5, learned threshold | 2 | 11 / 32 / 11 / 150 | 0.317 | 0.311 | 0.318 | 0.320 | 0.318 | 0.325 | +0.007 | +0.009 | 0.806 | 0.805 | 0.382 | 0.375 | 0.673 | 0.804 | 0.910 | 0.330 | 0.325 |
| probability, τ 0.1, learned threshold | 0.1 | 29 / 39 / 30 / 150 | 0.552 | 0.308 | 0.310 | 0.314 | 0.314 | 0.320 | +0.000 | +0.004 | 0.803 | 0.804 | 0.378 | 0.375 | 0.670 | 0.801 | 0.906 | 0.557 | 0.320 |
| probability, τ 0.1, learned threshold | 0.25 | 29 / 39 / 30 / 150 | 0.552 | 0.308 | 0.310 | 0.314 | 0.314 | 0.320 | +0.000 | +0.004 | 0.803 | 0.804 | 0.378 | 0.375 | 0.670 | 0.801 | 0.906 | 0.557 | 0.320 |
| probability, τ 0.1, learned threshold | 0.5 | 29 / 39 / 30 / 150 | 0.553 | 0.309 | 0.311 | 0.314 | 0.315 | 0.320 | +0.001 | +0.004 | 0.804 | 0.804 | 0.378 | 0.375 | 0.670 | 0.801 | 0.906 | 0.557 | 0.320 |
| probability, τ 0.1, learned threshold | 0.75 | 29 / 39 / 29 / 150 | 0.553 | 0.309 | 0.310 | 0.314 | 0.310 | 0.320 | +0.000 | +0.004 | 0.803 | 0.803 | 0.378 | 0.376 | 0.671 | 0.801 | 0.906 | 0.557 | 0.320 |
| probability, τ 0.1, learned threshold | 1 | 29 / 39 / 29 / 150 | 0.553 | 0.310 | 0.311 | 0.314 | 0.311 | 0.321 | +0.001 | +0.005 | 0.804 | 0.803 | 0.378 | 0.375 | 0.671 | 0.801 | 0.906 | 0.557 | 0.321 |
| probability, τ 0.1, learned threshold | 1.25 | 29 / 39 / 30 / 150 | 0.554 | 0.310 | 0.311 | 0.315 | 0.316 | 0.322 | +0.001 | +0.006 | 0.804 | 0.804 | 0.379 | 0.375 | 0.671 | 0.801 | 0.906 | 0.558 | 0.322 |
| probability, τ 0.1, learned threshold | 1.5 | 29 / 39 / 30 / 150 | 0.554 | 0.311 | 0.312 | 0.315 | 0.317 | 0.322 | +0.002 | +0.006 | 0.804 | 0.803 | 0.378 | 0.376 | 0.671 | 0.801 | 0.906 | 0.558 | 0.322 |
| probability, τ 0.1, learned threshold | 2 | 29 / 39 / 11 / 150 | 0.554 | 0.312 | 0.312 | 0.316 | 0.316 | 0.324 | +0.002 | +0.008 | 0.804 | 0.804 | 0.379 | 0.375 | 0.671 | 0.801 | 0.906 | 0.558 | 0.324 |
| probability, τ 1, learned threshold | 0.1 | 32 / 39 / 30 / 150 | 0.514 | 0.313 | 0.317 | 0.314 | 0.313 | 0.320 | +0.002 | +0.003 | 0.803 | 0.803 | 0.375 | 0.375 | 0.661 | 0.795 | 0.906 | 0.514 | 0.320 |
| probability, τ 1, learned threshold | 0.25 | 32 / 39 / 30 / 150 | 0.514 | 0.313 | 0.317 | 0.314 | 0.313 | 0.320 | +0.002 | +0.003 | 0.803 | 0.803 | 0.375 | 0.375 | 0.661 | 0.795 | 0.906 | 0.514 | 0.320 |
| probability, τ 1, learned threshold | 0.5 | 32 / 39 / 30 / 150 | 0.514 | 0.313 | 0.317 | 0.314 | 0.313 | 0.320 | +0.002 | +0.003 | 0.803 | 0.803 | 0.375 | 0.375 | 0.661 | 0.795 | 0.906 | 0.514 | 0.320 |
| probability, τ 1, learned threshold | 0.75 | 32 / 39 / 30 / 150 | 0.514 | 0.313 | 0.317 | 0.314 | 0.313 | 0.320 | +0.002 | +0.003 | 0.803 | 0.803 | 0.375 | 0.375 | 0.661 | 0.795 | 0.906 | 0.514 | 0.320 |
| probability, τ 1, learned threshold | 1 | 32 / 39 / 30 / 150 | 0.514 | 0.313 | 0.317 | 0.314 | 0.313 | 0.320 | +0.002 | +0.004 | 0.803 | 0.803 | 0.375 | 0.375 | 0.661 | 0.795 | 0.906 | 0.514 | 0.320 |
| probability, τ 1, learned threshold | 1.25 | 32 / 39 / 30 / 150 | 0.514 | 0.313 | 0.317 | 0.314 | 0.313 | 0.320 | +0.002 | +0.004 | 0.803 | 0.803 | 0.375 | 0.375 | 0.661 | 0.795 | 0.906 | 0.514 | 0.320 |
| probability, τ 1, learned threshold | 1.5 | 32 / 39 / 30 / 150 | 0.514 | 0.313 | 0.317 | 0.314 | 0.313 | 0.320 | +0.002 | +0.004 | 0.803 | 0.803 | 0.375 | 0.375 | 0.661 | 0.795 | 0.906 | 0.514 | 0.320 |
| probability, τ 1, learned threshold | 2 | 32 / 39 / 30 / 150 | 0.514 | 0.313 | 0.317 | 0.314 | 0.313 | 0.320 | +0.002 | +0.004 | 0.803 | 0.803 | 0.375 | 0.375 | 0.661 | 0.795 | 0.906 | 0.514 | 0.320 |
| log-probability, τ 0.5, in-batch quantile | 0.1 | 30 / 42 / 30 / 150 | 0.313 | 0.307 | 0.310 | 0.303 | 0.310 | 0.312 | -0.001 | -0.005 | 0.803 | 0.797 | 0.381 | 0.372 | 0.667 | 0.799 | 0.909 | 0.317 | 0.312 |
| log-probability, τ 0.5, in-batch quantile | 0.25 | 30 / 42 / 30 / 150 | 0.314 | 0.307 | 0.310 | 0.302 | 0.310 | 0.312 | -0.001 | -0.004 | 0.803 | 0.799 | 0.382 | 0.374 | 0.667 | 0.801 | 0.911 | 0.317 | 0.312 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 58 / 49 / 58 / 150 | 0.310 | 0.304 | 0.311 | 0.309 | 0.311 | 0.311 | +0.001 | -0.005 | 0.805 | 0.796 | 0.380 | 0.374 | 0.674 | 0.803 | 0.907 | 0.317 | 0.311 |
| log-probability, τ 0.5, in-batch quantile | 0.75 | 58 / 42 / 58 / 150 | 0.312 | 0.305 | 0.312 | 0.302 | 0.312 | 0.311 | +0.002 | -0.005 | 0.810 | 0.798 | 0.382 | 0.376 | 0.678 | 0.803 | 0.907 | 0.316 | 0.311 |
| log-probability, τ 0.5, in-batch quantile | 1 | 52 / 55 / 20 / 150 | 0.313 | 0.307 | 0.306 | 0.300 | 0.302 | 0.314 | -0.004 | -0.002 | 0.803 | 0.804 | 0.379 | 0.378 | 0.676 | 0.802 | 0.906 | 0.319 | 0.314 |
| log-probability, τ 0.5, in-batch quantile | 1.25 | 53 / 42 / 53 / 150 | 0.309 | 0.302 | 0.310 | 0.303 | 0.310 | 0.309 | -0.000 | -0.007 | 0.810 | 0.798 | 0.381 | 0.381 | 0.677 | 0.809 | 0.907 | 0.315 | 0.309 |
| log-probability, τ 0.5, in-batch quantile | 1.5 | 31 / 44 / 31 / 150 | 0.306 | 0.300 | 0.307 | 0.308 | 0.307 | 0.309 | -0.003 | -0.007 | 0.806 | 0.801 | 0.385 | 0.377 | 0.671 | 0.798 | 0.908 | 0.315 | 0.309 |
| log-probability, τ 0.5, in-batch quantile | 2 | 57 / 51 / 57 / 150 | 0.305 | 0.299 | 0.296 | 0.302 | 0.296 | 0.308 | -0.014 | -0.008 | 0.792 | 0.804 | 0.384 | 0.382 | 0.674 | 0.803 | 0.910 | 0.313 | 0.308 |
| probability, τ 0.1, in-batch quantile | 0.1 | 27 / 49 / 58 / 150 | 0.550 | 0.305 | 0.304 | 0.305 | 0.309 | 0.313 | -0.006 | -0.003 | 0.798 | 0.799 | 0.384 | 0.374 | 0.673 | 0.799 | 0.907 | 0.555 | 0.313 |
| probability, τ 0.1, in-batch quantile | 0.25 | 30 / 42 / 47 / 150 | 0.549 | 0.305 | 0.307 | 0.302 | 0.300 | 0.307 | -0.003 | -0.009 | 0.804 | 0.798 | 0.383 | 0.376 | 0.663 | 0.802 | 0.908 | 0.553 | 0.307 |
| probability, τ 0.1, in-batch quantile | 0.5 | 52 / 39 / 52 / 150 | 0.545 | 0.295 | 0.298 | 0.301 | 0.298 | 0.300 | -0.012 | -0.016 | 0.802 | 0.798 | 0.383 | 0.377 | 0.671 | 0.805 | 0.912 | 0.550 | 0.300 |
| probability, τ 0.1, in-batch quantile | 0.75 | 42 / 82 / 42 / 150 | 0.541 | 0.288 | 0.294 | 0.290 | 0.294 | 0.299 | -0.016 | -0.017 | 0.802 | 0.802 | 0.385 | 0.383 | 0.671 | 0.802 | 0.911 | 0.547 | 0.299 |
| probability, τ 0.1, in-batch quantile | 1 | 64 / 81 / 84 / 150 | 0.538 | 0.295 | 0.288 | 0.286 | 0.283 | 0.287 | -0.023 | -0.029 | 0.798 | 0.796 | 0.387 | 0.381 | 0.683 | 0.809 | 0.909 | 0.539 | 0.287 |
| probability, τ 0.1, in-batch quantile | 1.25 | 52 / 80 / 84 / 150 | 0.533 | 0.292 | 0.296 | 0.287 | 0.285 | 0.287 | -0.014 | -0.029 | 0.803 | 0.798 | 0.385 | 0.391 | 0.674 | 0.806 | 0.910 | 0.537 | 0.287 |
| probability, τ 0.1, in-batch quantile | 1.5 | 65 / 83 / 97 / 150 | 0.534 | 0.296 | 0.290 | 0.281 | 0.281 | 0.284 | -0.020 | -0.032 | 0.802 | 0.799 | 0.386 | 0.383 | 0.676 | 0.809 | 0.911 | 0.533 | 0.284 |
| probability, τ 0.1, in-batch quantile | 2 | 70 / 80 / 102 / 150 | 0.525 | 0.288 | 0.292 | 0.284 | 0.277 | 0.281 | -0.018 | -0.035 | 0.802 | 0.797 | 0.384 | 0.395 | 0.676 | 0.807 | 0.910 | 0.527 | 0.281 |
| probability, τ 1, in-batch quantile | 0.1 | 44 / 42 / 27 / 150 | 0.513 | 0.308 | 0.314 | 0.302 | 0.306 | 0.312 | -0.002 | -0.004 | 0.808 | 0.798 | 0.378 | 0.373 | 0.667 | 0.801 | 0.908 | 0.514 | 0.312 |
| probability, τ 1, in-batch quantile | 0.25 | 30 / 49 / 30 / 150 | 0.513 | 0.305 | 0.310 | 0.307 | 0.310 | 0.311 | -0.005 | -0.005 | 0.803 | 0.800 | 0.381 | 0.372 | 0.668 | 0.799 | 0.908 | 0.514 | 0.311 |
| probability, τ 1, in-batch quantile | 0.5 | 56 / 49 / 30 / 150 | 0.513 | 0.306 | 0.305 | 0.307 | 0.307 | 0.310 | -0.010 | -0.006 | 0.797 | 0.797 | 0.378 | 0.376 | 0.670 | 0.801 | 0.903 | 0.514 | 0.310 |
| probability, τ 1, in-batch quantile | 0.75 | 28 / 42 / 52 / 150 | 0.513 | 0.313 | 0.307 | 0.302 | 0.309 | 0.313 | -0.008 | -0.003 | 0.799 | 0.804 | 0.383 | 0.374 | 0.670 | 0.797 | 0.902 | 0.514 | 0.313 |
| probability, τ 1, in-batch quantile | 1 | 74 / 31 / 53 / 150 | 0.513 | 0.307 | 0.307 | 0.308 | 0.310 | 0.309 | -0.009 | -0.007 | 0.797 | 0.799 | 0.375 | 0.376 | 0.670 | 0.801 | 0.906 | 0.514 | 0.309 |
| probability, τ 1, in-batch quantile | 1.25 | 74 / 74 / 47 / 150 | 0.513 | 0.305 | 0.307 | 0.307 | 0.310 | 0.306 | -0.008 | -0.010 | 0.796 | 0.799 | 0.379 | 0.375 | 0.669 | 0.805 | 0.904 | 0.514 | 0.306 |
| probability, τ 1, in-batch quantile | 1.5 | 74 / 42 / 74 / 150 | 0.512 | 0.301 | 0.311 | 0.308 | 0.311 | 0.309 | -0.004 | -0.007 | 0.805 | 0.805 | 0.374 | 0.377 | 0.666 | 0.800 | 0.907 | 0.514 | 0.309 |
| probability, τ 1, in-batch quantile | 2 | 64 / 42 / 53 / 150 | 0.512 | 0.302 | 0.292 | 0.300 | 0.303 | 0.307 | -0.023 | -0.009 | 0.793 | 0.804 | 0.382 | 0.383 | 0.667 | 0.805 | 0.911 | 0.513 | 0.307 |

## α = 0.2 (target coverage 0.8), 1-layer Transformer, qwen3_5_9b: headline

| Arm | Weight | Epoch | Val rel. size | Test rel. size, selected | vs like-for-like control [95% CI] | vs control (headline) [95% CI] | vs baseline, best | Test coverage, selected [95% CI] | Weight, last | Test rel. size, last | vs control, last [95% CI] | vs baseline, last | Test coverage, last [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline (cp_ce_converged), lowest validation loss / last | | 17 / 500 | 0.253 | 0.245 | | | | 0.803 [0.792, 0.815] | | 0.295 | | | 0.805 [0.793, 0.817] |
| cross-entropy continued (control), lowest validation cross-entropy / last | | 15 | 0.296 | 0.296 | | | +0.051 | 0.802 [0.791, 0.814] | | 0.301 | | +0.005 | 0.804 [0.792, 0.816] |
| control at the epoch of lowest validation soft size, log-probability, τ 0.5 | | 41 | 0.292 | 0.293 | | | +0.048 | 0.796 [0.784, 0.808] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 0.1 | | 31 | 0.293 | 0.299 | | | +0.055 | 0.803 [0.791, 0.815] | | | | | |
| control at the epoch of lowest validation soft size, probability, τ 1 | | 30 | 0.294 | 0.294 | | | +0.050 | 0.796 [0.785, 0.808] | | | | | |
| log-probability, τ 0.5, learned threshold | 0.75 | 17 | 0.294 | 0.296 | +0.003 [+0.001, +0.006] | +0.000 [-0.002, +0.002] | +0.051 | 0.802 [0.791, 0.814] | 0.25 | 0.303 | +0.003 [+0.001, +0.004] | +0.008 | 0.811 [0.800, 0.822] |
| probability, τ 0.1, learned threshold | 1.25 | 31 | 0.294 | 0.298 | -0.002 [-0.004, +0.000] | +0.002 [-0.000, +0.004] | +0.053 | 0.803 [0.791, 0.815] | 0.5 | 0.303 | +0.003 [+0.001, +0.004] | +0.008 | 0.811 [0.800, 0.822] |
| probability, τ 1, learned threshold | 1.5 | 17 | 0.295 | 0.296 | +0.001 [-0.001, +0.004] | -0.000 [-0.003, +0.002] | +0.051 | 0.802 [0.791, 0.814] | 0.1 | 0.303 | +0.003 [+0.001, +0.004] | +0.008 | 0.811 [0.800, 0.822] |
| log-probability, τ 0.5, in-batch quantile | 1 | 73 | 0.288 | 0.299 | +0.006 [+0.004, +0.008] | +0.003 [+0.000, +0.005] | +0.054 | 0.807 [0.795, 0.818] | 1 | 0.302 | +0.001 [-0.000, +0.003] | +0.006 | 0.807 [0.796, 0.818] |
| probability, τ 0.1, in-batch quantile | 2 | 85 | 0.276 | 0.281 | -0.018 [-0.021, -0.015] | -0.015 [-0.018, -0.012] | +0.036 | 0.798 [0.787, 0.810] | 2 | 0.283 | -0.018 [-0.020, -0.015] | -0.013 | 0.801 [0.789, 0.813] |
| probability, τ 1, in-batch quantile | 2 | 62 | 0.290 | 0.294 | -0.000 [-0.003, +0.003] | -0.001 [-0.004, +0.001] | +0.050 | 0.799 [0.788, 0.812] | 2 | 0.292 | -0.009 [-0.010, -0.007] | -0.003 | 0.800 [0.788, 0.812] |

### α = 0.2 (target coverage 0.8), 1-layer Transformer, qwen3_5_9b: every run

| Arm | Weight | Epochs: selected / val. loss / val. set size / last | Val soft size, selected | Val rel. size, selected | Test rel. size: selected | lowest val. loss | lowest val. set size | last | vs like-for-like control, selected | vs control, last | Test coverage, selected | Test coverage, last | Top-1, selected | Top-1, last | Top-3, selected | Top-5, selected | Top-8, selected | Soft size of its loss at the test threshold, last | Test rel. size, last (real) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control, selected by the validation soft size of log-probability, τ 0.5 | | 41 / 15 / 41 / 150 | 0.295 | 0.292 | 0.293 | 0.296 | 0.293 | 0.301 | | | 0.796 | 0.804 | 0.397 | 0.393 | 0.670 | 0.800 | 0.901 | | 0.301 |
| control, selected by the validation soft size of probability, τ 0.1 | | 31 / 15 / 41 / 150 | 0.554 | 0.293 | 0.299 | 0.296 | 0.293 | 0.301 | | | 0.803 | 0.804 | 0.398 | 0.393 | 0.667 | 0.801 | 0.903 | | 0.301 |
| control, selected by the validation soft size of probability, τ 1 | | 30 / 15 / 41 / 150 | 0.514 | 0.294 | 0.294 | 0.296 | 0.293 | 0.301 | | | 0.796 | 0.804 | 0.396 | 0.393 | 0.664 | 0.798 | 0.900 | | 0.301 |
| log-probability, τ 0.5, learned threshold | 0.1 | 30 / 17 / 17 / 150 | 0.298 | 0.295 | 0.300 | 0.296 | 0.296 | 0.303 | +0.007 | +0.003 | 0.803 | 0.811 | 0.396 | 0.394 | 0.667 | 0.799 | 0.900 | 0.306 | 0.303 |
| log-probability, τ 0.5, learned threshold | 0.25 | 30 / 17 / 17 / 150 | 0.298 | 0.295 | 0.300 | 0.296 | 0.296 | 0.303 | +0.007 | +0.003 | 0.803 | 0.811 | 0.396 | 0.393 | 0.667 | 0.799 | 0.901 | 0.306 | 0.303 |
| log-probability, τ 0.5, learned threshold | 0.5 | 17 / 17 / 17 / 150 | 0.299 | 0.295 | 0.296 | 0.296 | 0.296 | 0.303 | +0.004 | +0.002 | 0.803 | 0.810 | 0.394 | 0.393 | 0.670 | 0.798 | 0.906 | 0.306 | 0.303 |
| log-probability, τ 0.5, learned threshold | 0.75 | 17 / 17 / 17 / 150 | 0.298 | 0.294 | 0.296 | 0.296 | 0.296 | 0.303 | +0.003 | +0.003 | 0.802 | 0.810 | 0.394 | 0.394 | 0.670 | 0.797 | 0.906 | 0.306 | 0.303 |
| log-probability, τ 0.5, learned threshold | 1 | 31 / 17 / 17 / 150 | 0.299 | 0.295 | 0.298 | 0.296 | 0.296 | 0.303 | +0.005 | +0.003 | 0.803 | 0.810 | 0.399 | 0.393 | 0.666 | 0.802 | 0.902 | 0.306 | 0.303 |
| log-probability, τ 0.5, learned threshold | 1.25 | 31 / 17 / 17 / 150 | 0.298 | 0.295 | 0.298 | 0.296 | 0.296 | 0.304 | +0.005 | +0.004 | 0.803 | 0.810 | 0.399 | 0.394 | 0.667 | 0.802 | 0.902 | 0.307 | 0.304 |
| log-probability, τ 0.5, learned threshold | 1.5 | 17 / 17 / 17 / 150 | 0.299 | 0.295 | 0.296 | 0.296 | 0.296 | 0.304 | +0.003 | +0.004 | 0.802 | 0.810 | 0.395 | 0.394 | 0.670 | 0.797 | 0.906 | 0.307 | 0.304 |
| log-probability, τ 0.5, learned threshold | 2 | 17 / 17 / 17 / 150 | 0.299 | 0.295 | 0.297 | 0.297 | 0.297 | 0.304 | +0.004 | +0.003 | 0.802 | 0.809 | 0.395 | 0.394 | 0.671 | 0.797 | 0.905 | 0.307 | 0.304 |
| probability, τ 0.1, learned threshold | 0.1 | 17 / 17 / 17 / 150 | 0.554 | 0.295 | 0.296 | 0.296 | 0.296 | 0.303 | -0.003 | +0.003 | 0.802 | 0.811 | 0.394 | 0.394 | 0.670 | 0.797 | 0.906 | 0.557 | 0.303 |
| probability, τ 0.1, learned threshold | 0.25 | 17 / 17 / 17 / 150 | 0.555 | 0.295 | 0.296 | 0.296 | 0.296 | 0.303 | -0.004 | +0.003 | 0.802 | 0.811 | 0.394 | 0.393 | 0.670 | 0.797 | 0.906 | 0.557 | 0.303 |
| probability, τ 0.1, learned threshold | 0.5 | 17 / 17 / 17 / 150 | 0.554 | 0.295 | 0.296 | 0.296 | 0.296 | 0.303 | -0.003 | +0.003 | 0.803 | 0.811 | 0.394 | 0.394 | 0.670 | 0.797 | 0.906 | 0.557 | 0.303 |
| probability, τ 0.1, learned threshold | 0.75 | 31 / 17 / 17 / 150 | 0.554 | 0.295 | 0.298 | 0.296 | 0.296 | 0.303 | -0.002 | +0.003 | 0.803 | 0.810 | 0.399 | 0.394 | 0.667 | 0.802 | 0.901 | 0.557 | 0.303 |
| probability, τ 0.1, learned threshold | 1 | 31 / 17 / 31 / 150 | 0.554 | 0.294 | 0.297 | 0.297 | 0.297 | 0.303 | -0.002 | +0.003 | 0.803 | 0.810 | 0.399 | 0.393 | 0.666 | 0.802 | 0.901 | 0.557 | 0.303 |
| probability, τ 0.1, learned threshold | 1.25 | 31 / 17 / 31 / 150 | 0.554 | 0.294 | 0.298 | 0.297 | 0.298 | 0.304 | -0.002 | +0.003 | 0.803 | 0.811 | 0.399 | 0.394 | 0.666 | 0.802 | 0.902 | 0.557 | 0.304 |
| probability, τ 0.1, learned threshold | 1.5 | 31 / 17 / 31 / 150 | 0.554 | 0.294 | 0.298 | 0.297 | 0.298 | 0.304 | -0.002 | +0.004 | 0.803 | 0.811 | 0.399 | 0.394 | 0.666 | 0.802 | 0.901 | 0.557 | 0.304 |
| probability, τ 0.1, learned threshold | 2 | 31 / 17 / 31 / 150 | 0.555 | 0.295 | 0.298 | 0.297 | 0.298 | 0.304 | -0.002 | +0.004 | 0.803 | 0.811 | 0.399 | 0.394 | 0.666 | 0.802 | 0.902 | 0.557 | 0.304 |
| probability, τ 1, learned threshold | 0.1 | 17 / 17 / 17 / 150 | 0.514 | 0.295 | 0.296 | 0.296 | 0.296 | 0.303 | +0.001 | +0.003 | 0.802 | 0.811 | 0.394 | 0.394 | 0.670 | 0.797 | 0.906 | 0.515 | 0.303 |
| probability, τ 1, learned threshold | 0.25 | 17 / 17 / 17 / 150 | 0.514 | 0.295 | 0.296 | 0.296 | 0.296 | 0.303 | +0.001 | +0.003 | 0.802 | 0.811 | 0.394 | 0.394 | 0.670 | 0.797 | 0.906 | 0.515 | 0.303 |
| probability, τ 1, learned threshold | 0.5 | 17 / 17 / 17 / 150 | 0.514 | 0.295 | 0.296 | 0.296 | 0.296 | 0.303 | +0.001 | +0.003 | 0.802 | 0.811 | 0.394 | 0.394 | 0.670 | 0.797 | 0.906 | 0.515 | 0.303 |
| probability, τ 1, learned threshold | 0.75 | 17 / 17 / 17 / 150 | 0.514 | 0.295 | 0.296 | 0.296 | 0.296 | 0.303 | +0.001 | +0.003 | 0.802 | 0.811 | 0.394 | 0.394 | 0.670 | 0.797 | 0.906 | 0.515 | 0.303 |
| probability, τ 1, learned threshold | 1 | 17 / 17 / 17 / 150 | 0.514 | 0.295 | 0.296 | 0.296 | 0.296 | 0.303 | +0.001 | +0.003 | 0.802 | 0.811 | 0.394 | 0.394 | 0.670 | 0.797 | 0.906 | 0.515 | 0.303 |
| probability, τ 1, learned threshold | 1.25 | 17 / 17 / 17 / 150 | 0.514 | 0.295 | 0.296 | 0.296 | 0.296 | 0.303 | +0.001 | +0.003 | 0.802 | 0.811 | 0.394 | 0.394 | 0.670 | 0.797 | 0.906 | 0.515 | 0.303 |
| probability, τ 1, learned threshold | 1.5 | 17 / 17 / 17 / 150 | 0.514 | 0.295 | 0.296 | 0.296 | 0.296 | 0.303 | +0.001 | +0.003 | 0.802 | 0.811 | 0.394 | 0.394 | 0.670 | 0.797 | 0.906 | 0.515 | 0.303 |
| probability, τ 1, learned threshold | 2 | 17 / 17 / 17 / 150 | 0.514 | 0.295 | 0.296 | 0.296 | 0.296 | 0.303 | +0.001 | +0.003 | 0.802 | 0.811 | 0.394 | 0.394 | 0.670 | 0.797 | 0.906 | 0.515 | 0.303 |
| log-probability, τ 0.5, in-batch quantile | 0.1 | 28 / 56 / 28 / 150 | 0.294 | 0.291 | 0.291 | 0.298 | 0.291 | 0.298 | -0.002 | -0.003 | 0.793 | 0.804 | 0.394 | 0.402 | 0.664 | 0.799 | 0.902 | 0.301 | 0.298 |
| log-probability, τ 0.5, in-batch quantile | 0.25 | 31 / 56 / 28 / 150 | 0.295 | 0.292 | 0.292 | 0.297 | 0.295 | 0.300 | -0.001 | -0.001 | 0.801 | 0.805 | 0.400 | 0.401 | 0.670 | 0.802 | 0.904 | 0.303 | 0.300 |
| log-probability, τ 0.5, in-batch quantile | 0.5 | 28 / 56 / 28 / 150 | 0.294 | 0.290 | 0.293 | 0.298 | 0.293 | 0.296 | +0.000 | -0.004 | 0.796 | 0.803 | 0.395 | 0.401 | 0.664 | 0.799 | 0.901 | 0.300 | 0.296 |
| log-probability, τ 0.5, in-batch quantile | 0.75 | 28 / 51 / 28 / 150 | 0.294 | 0.291 | 0.293 | 0.293 | 0.293 | 0.300 | -0.000 | -0.001 | 0.794 | 0.805 | 0.393 | 0.399 | 0.669 | 0.800 | 0.902 | 0.303 | 0.300 |
| log-probability, τ 0.5, in-batch quantile | 1 | 73 / 32 / 73 / 150 | 0.292 | 0.288 | 0.299 | 0.294 | 0.299 | 0.302 | +0.006 | +0.001 | 0.807 | 0.807 | 0.406 | 0.401 | 0.673 | 0.802 | 0.905 | 0.304 | 0.302 |
| log-probability, τ 0.5, in-batch quantile | 1.25 | 56 / 56 / 56 / 150 | 0.292 | 0.289 | 0.297 | 0.297 | 0.297 | 0.298 | +0.004 | -0.003 | 0.807 | 0.805 | 0.400 | 0.399 | 0.667 | 0.802 | 0.905 | 0.301 | 0.298 |
| log-probability, τ 0.5, in-batch quantile | 1.5 | 78 / 51 / 78 / 150 | 0.294 | 0.290 | 0.296 | 0.294 | 0.296 | 0.295 | +0.004 | -0.005 | 0.805 | 0.806 | 0.397 | 0.401 | 0.668 | 0.801 | 0.902 | 0.299 | 0.295 |
| log-probability, τ 0.5, in-batch quantile | 2 | 18 / 56 / 78 / 150 | 0.295 | 0.291 | 0.296 | 0.293 | 0.294 | 0.296 | +0.003 | -0.005 | 0.801 | 0.803 | 0.395 | 0.403 | 0.669 | 0.805 | 0.900 | 0.300 | 0.296 |
| probability, τ 0.1, in-batch quantile | 0.1 | 32 / 56 / 32 / 150 | 0.553 | 0.291 | 0.296 | 0.297 | 0.296 | 0.300 | -0.003 | -0.000 | 0.806 | 0.807 | 0.395 | 0.402 | 0.669 | 0.803 | 0.904 | 0.556 | 0.300 |
| probability, τ 0.1, in-batch quantile | 0.25 | 39 / 51 / 88 / 150 | 0.553 | 0.294 | 0.301 | 0.292 | 0.300 | 0.298 | +0.002 | -0.002 | 0.807 | 0.804 | 0.395 | 0.400 | 0.670 | 0.799 | 0.902 | 0.556 | 0.298 |
| probability, τ 0.1, in-batch quantile | 0.5 | 62 / 74 / 77 / 150 | 0.551 | 0.290 | 0.297 | 0.291 | 0.291 | 0.295 | -0.002 | -0.005 | 0.805 | 0.804 | 0.401 | 0.399 | 0.667 | 0.797 | 0.902 | 0.554 | 0.295 |
| probability, τ 0.1, in-batch quantile | 0.75 | 46 / 72 / 46 / 150 | 0.549 | 0.287 | 0.289 | 0.297 | 0.289 | 0.289 | -0.010 | -0.011 | 0.795 | 0.802 | 0.396 | 0.400 | 0.671 | 0.807 | 0.904 | 0.552 | 0.289 |
| probability, τ 0.1, in-batch quantile | 1 | 60 / 62 / 101 / 150 | 0.548 | 0.285 | 0.288 | 0.296 | 0.288 | 0.292 | -0.011 | -0.009 | 0.795 | 0.804 | 0.400 | 0.404 | 0.669 | 0.806 | 0.907 | 0.552 | 0.292 |
| probability, τ 0.1, in-batch quantile | 1.25 | 39 / 84 / 35 / 150 | 0.548 | 0.291 | 0.294 | 0.284 | 0.293 | 0.283 | -0.005 | -0.017 | 0.802 | 0.800 | 0.392 | 0.406 | 0.666 | 0.799 | 0.905 | 0.548 | 0.283 |
| probability, τ 0.1, in-batch quantile | 1.5 | 79 / 85 / 81 / 150 | 0.544 | 0.283 | 0.284 | 0.282 | 0.284 | 0.283 | -0.016 | -0.017 | 0.799 | 0.798 | 0.400 | 0.403 | 0.676 | 0.814 | 0.908 | 0.548 | 0.283 |
| probability, τ 0.1, in-batch quantile | 2 | 85 / 83 / 125 / 150 | 0.540 | 0.276 | 0.281 | 0.278 | 0.284 | 0.283 | -0.018 | -0.018 | 0.798 | 0.801 | 0.402 | 0.402 | 0.681 | 0.811 | 0.912 | 0.545 | 0.283 |
| probability, τ 1, in-batch quantile | 0.1 | 56 / 56 / 28 / 150 | 0.514 | 0.293 | 0.296 | 0.296 | 0.292 | 0.296 | +0.002 | -0.004 | 0.803 | 0.802 | 0.395 | 0.402 | 0.668 | 0.801 | 0.904 | 0.514 | 0.296 |
| probability, τ 1, in-batch quantile | 0.25 | 56 / 56 / 28 / 150 | 0.514 | 0.295 | 0.295 | 0.295 | 0.290 | 0.295 | +0.000 | -0.005 | 0.802 | 0.803 | 0.397 | 0.400 | 0.667 | 0.802 | 0.904 | 0.514 | 0.295 |
| probability, τ 1, in-batch quantile | 0.5 | 56 / 56 / 64 / 150 | 0.514 | 0.292 | 0.293 | 0.293 | 0.290 | 0.298 | -0.001 | -0.003 | 0.799 | 0.802 | 0.399 | 0.399 | 0.666 | 0.804 | 0.903 | 0.514 | 0.298 |
| probability, τ 1, in-batch quantile | 0.75 | 15 / 63 / 15 / 150 | 0.514 | 0.291 | 0.298 | 0.294 | 0.298 | 0.301 | +0.004 | +0.000 | 0.803 | 0.808 | 0.393 | 0.402 | 0.661 | 0.801 | 0.902 | 0.514 | 0.301 |
| probability, τ 1, in-batch quantile | 1 | 33 / 56 / 27 / 150 | 0.514 | 0.294 | 0.301 | 0.292 | 0.295 | 0.300 | +0.006 | -0.001 | 0.805 | 0.806 | 0.395 | 0.403 | 0.664 | 0.802 | 0.900 | 0.514 | 0.300 |
| probability, τ 1, in-batch quantile | 1.25 | 63 / 64 / 88 / 150 | 0.514 | 0.293 | 0.292 | 0.295 | 0.297 | 0.295 | -0.003 | -0.006 | 0.800 | 0.803 | 0.397 | 0.399 | 0.669 | 0.805 | 0.905 | 0.514 | 0.295 |
| probability, τ 1, in-batch quantile | 1.5 | 56 / 56 / 47 / 150 | 0.514 | 0.291 | 0.292 | 0.292 | 0.297 | 0.296 | -0.003 | -0.004 | 0.797 | 0.808 | 0.399 | 0.403 | 0.672 | 0.800 | 0.904 | 0.514 | 0.296 |
| probability, τ 1, in-batch quantile | 2 | 62 / 56 / 73 / 150 | 0.513 | 0.290 | 0.294 | 0.293 | 0.290 | 0.292 | -0.000 | -0.009 | 0.799 | 0.800 | 0.395 | 0.402 | 0.667 | 0.800 | 0.898 | 0.514 | 0.292 |

## Convergence

50 of 294 runs have a training loss that does not meet the 1% rule (relative change of the mean of the last 10% of epochs against the 10% before); the absolute change is given beside it, since a loss near zero can fail the relative rule on noise alone.

| Scorer | α | Arm | Weight | Epochs | Cls: first N | Cls: stays from N | Cls: rel. change, last 10% | Cls: abs. change, last 10% | Cls: converged (1% rule) | Size: first N | Size: stays from N | Size: rel. change, last 10% | Size: abs. change, last 10% | Size: converged (1% rule) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 0.05 | cross-entropy continued (control) |  | 150 | 10 | 129 | 0.22% | -0.0017 | yes | not trained | | | |  |
| per-step MLP | 0.05 | log-probability, τ 0.5, learned threshold | 0.1 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 14 | 142 | 0.70% | -0.0013 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, learned threshold | 0.25 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 15 | 142 | 0.67% | -0.0012 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, learned threshold | 0.5 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 15 | 142 | 0.92% | -0.0016 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, learned threshold | 0.75 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 15 | 142 | 0.77% | -0.0013 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, learned threshold | 1 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 11 | 142 | 0.74% | -0.0013 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, learned threshold | 1.25 | 150 | 10 | 118 | 0.15% | +0.0012 | yes | 11 | 142 | 0.71% | -0.0012 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, learned threshold | 1.5 | 150 | 10 | 118 | 0.14% | +0.0012 | yes | 11 | 148 | 0.60% | -0.0010 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, learned threshold | 2 | 150 | 10 | 120 | 0.12% | +0.0010 | yes | 11 | 142 | 0.53% | -0.0009 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, learned threshold | 0.1 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 10 | 92 | 0.40% | -0.0019 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, learned threshold | 0.25 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 10 | 91 | 0.41% | -0.0019 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, learned threshold | 0.5 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 10 | 91 | 0.37% | -0.0018 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, learned threshold | 0.75 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 10 | 91 | 0.38% | -0.0018 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, learned threshold | 1 | 150 | 10 | 117 | 0.17% | +0.0014 | yes | 10 | 91 | 0.36% | -0.0017 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, learned threshold | 1.25 | 150 | 10 | 117 | 0.17% | +0.0014 | yes | 10 | 91 | 0.36% | -0.0018 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, learned threshold | 1.5 | 150 | 10 | 117 | 0.17% | +0.0014 | yes | 10 | 91 | 0.38% | -0.0018 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, learned threshold | 2 | 150 | 10 | 100 | 0.18% | +0.0014 | yes | 10 | 91 | 0.37% | -0.0018 | yes |
| per-step MLP | 0.05 | probability, τ 1, learned threshold | 0.1 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| per-step MLP | 0.05 | probability, τ 1, learned threshold | 0.25 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| per-step MLP | 0.05 | probability, τ 1, learned threshold | 0.5 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| per-step MLP | 0.05 | probability, τ 1, learned threshold | 0.75 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| per-step MLP | 0.05 | probability, τ 1, learned threshold | 1 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| per-step MLP | 0.05 | probability, τ 1, learned threshold | 1.25 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| per-step MLP | 0.05 | probability, τ 1, learned threshold | 1.5 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 10 | 0.04% | -0.0002 | yes |
| per-step MLP | 0.05 | probability, τ 1, learned threshold | 2 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 10 | 0.05% | -0.0002 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, in-batch quantile | 0.1 | 150 | 10 | 123 | 0.64% | +0.0053 | yes | 11 | never | 1.41% | -0.0028 | **no** |
| per-step MLP | 0.05 | log-probability, τ 0.5, in-batch quantile | 0.25 | 150 | 10 | 135 | 0.60% | +0.0050 | yes | 12 | never | 1.15% | -0.0023 | **no** |
| per-step MLP | 0.05 | log-probability, τ 0.5, in-batch quantile | 0.5 | 150 | 10 | 135 | 0.58% | +0.0049 | yes | 10 | never | 1.03% | -0.0020 | **no** |
| per-step MLP | 0.05 | log-probability, τ 0.5, in-batch quantile | 0.75 | 150 | 10 | 135 | 0.64% | +0.0055 | yes | 11 | 150 | 0.81% | -0.0016 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, in-batch quantile | 1 | 150 | 10 | 136 | 0.34% | +0.0030 | yes | 11 | 150 | 0.82% | -0.0017 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, in-batch quantile | 1.25 | 150 | 10 | 138 | 0.36% | +0.0032 | yes | 10 | never | 1.03% | -0.0022 | **no** |
| per-step MLP | 0.05 | log-probability, τ 0.5, in-batch quantile | 1.5 | 150 | 10 | 129 | 0.50% | +0.0046 | yes | 10 | 150 | 0.90% | -0.0019 | yes |
| per-step MLP | 0.05 | log-probability, τ 0.5, in-batch quantile | 2 | 150 | 10 | 129 | 0.12% | +0.0011 | yes | 11 | never | 1.14% | -0.0025 | **no** |
| per-step MLP | 0.05 | probability, τ 0.1, in-batch quantile | 0.1 | 150 | 10 | 129 | 0.63% | +0.0053 | yes | 10 | 92 | 0.79% | -0.0038 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, in-batch quantile | 0.25 | 150 | 10 | 129 | 0.59% | +0.0049 | yes | 10 | 92 | 0.74% | -0.0036 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, in-batch quantile | 0.5 | 150 | 10 | 123 | 0.50% | +0.0042 | yes | 11 | 92 | 0.47% | -0.0023 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, in-batch quantile | 0.75 | 150 | 10 | 129 | 0.56% | +0.0048 | yes | 11 | 93 | 0.74% | -0.0035 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, in-batch quantile | 1 | 150 | 10 | 138 | 0.61% | +0.0053 | yes | 10 | 93 | 0.67% | -0.0032 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, in-batch quantile | 1.25 | 150 | 10 | 123 | 0.43% | +0.0039 | yes | 11 | 110 | 0.42% | -0.0020 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, in-batch quantile | 1.5 | 150 | 10 | 124 | 0.44% | +0.0040 | yes | 10 | 110 | 0.59% | -0.0028 | yes |
| per-step MLP | 0.05 | probability, τ 0.1, in-batch quantile | 2 | 150 | 10 | 129 | 0.21% | +0.0020 | yes | 10 | 113 | 0.68% | -0.0032 | yes |
| per-step MLP | 0.05 | probability, τ 1, in-batch quantile | 0.1 | 150 | 10 | 129 | 0.65% | +0.0054 | yes | 10 | 10 | 0.08% | -0.0004 | yes |
| per-step MLP | 0.05 | probability, τ 1, in-batch quantile | 0.25 | 150 | 10 | 129 | 0.64% | +0.0054 | yes | 10 | 10 | 0.09% | -0.0004 | yes |
| per-step MLP | 0.05 | probability, τ 1, in-batch quantile | 0.5 | 150 | 10 | 129 | 0.64% | +0.0053 | yes | 10 | 10 | 0.09% | -0.0004 | yes |
| per-step MLP | 0.05 | probability, τ 1, in-batch quantile | 0.75 | 150 | 10 | 135 | 0.64% | +0.0053 | yes | 10 | 10 | 0.08% | -0.0004 | yes |
| per-step MLP | 0.05 | probability, τ 1, in-batch quantile | 1 | 150 | 10 | 135 | 0.62% | +0.0051 | yes | 10 | 10 | 0.09% | -0.0005 | yes |
| per-step MLP | 0.05 | probability, τ 1, in-batch quantile | 1.25 | 150 | 10 | 123 | 0.60% | +0.0050 | yes | 10 | 10 | 0.08% | -0.0004 | yes |
| per-step MLP | 0.05 | probability, τ 1, in-batch quantile | 1.5 | 150 | 10 | 135 | 0.60% | +0.0050 | yes | 10 | 10 | 0.09% | -0.0005 | yes |
| per-step MLP | 0.05 | probability, τ 1, in-batch quantile | 2 | 150 | 10 | 123 | 0.62% | +0.0052 | yes | 10 | 10 | 0.08% | -0.0004 | yes |
| per-step MLP | 0.1 | cross-entropy continued (control) |  | 150 | 10 | 129 | 0.22% | -0.0017 | yes | not trained | | | |  |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 0.1 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 13 | 141 | 0.38% | -0.0005 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 0.25 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 13 | 141 | 0.35% | -0.0004 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 0.5 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 13 | 142 | 0.46% | -0.0006 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 0.75 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 13 | 142 | 0.41% | -0.0005 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 1 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 13 | 142 | 0.34% | -0.0004 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 1.25 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 13 | 142 | 0.32% | -0.0004 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 1.5 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 13 | 142 | 0.36% | -0.0004 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, learned threshold | 2 | 150 | 10 | 117 | 0.15% | +0.0012 | yes | 13 | 142 | 0.45% | -0.0006 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, learned threshold | 0.1 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 13 | 141 | 0.56% | -0.0020 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, learned threshold | 0.25 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 13 | 141 | 0.48% | -0.0017 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, learned threshold | 0.5 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 13 | 142 | 0.55% | -0.0020 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, learned threshold | 0.75 | 150 | 10 | 117 | 0.17% | +0.0014 | yes | 13 | 142 | 0.57% | -0.0021 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, learned threshold | 1 | 150 | 10 | 117 | 0.17% | +0.0014 | yes | 10 | 142 | 0.63% | -0.0023 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, learned threshold | 1.25 | 150 | 10 | 117 | 0.17% | +0.0014 | yes | 10 | 142 | 0.62% | -0.0023 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, learned threshold | 1.5 | 150 | 10 | 117 | 0.18% | +0.0014 | yes | 13 | 142 | 0.61% | -0.0022 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, learned threshold | 2 | 150 | 10 | 100 | 0.18% | +0.0014 | yes | 10 | 142 | 0.66% | -0.0024 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 0.1 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 0.25 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 0.5 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 0.75 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 1 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 1.25 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 1.5 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| per-step MLP | 0.1 | probability, τ 1, learned threshold | 2 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 10 | 0.05% | -0.0003 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.1 | 150 | 10 | 135 | 0.67% | +0.0056 | yes | 11 | 142 | 0.86% | -0.0012 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.25 | 150 | 10 | 129 | 0.63% | +0.0052 | yes | 11 | 142 | 0.70% | -0.0010 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.5 | 150 | 10 | 135 | 0.61% | +0.0052 | yes | 11 | 143 | 0.73% | -0.0010 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.75 | 150 | 11 | 129 | 0.56% | +0.0048 | yes | 13 | never | 1.04% | -0.0015 | **no** |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 1 | 150 | 10 | 138 | 0.60% | +0.0052 | yes | 10 | 142 | 0.86% | -0.0013 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 1.25 | 150 | 10 | 129 | 0.44% | +0.0039 | yes | 10 | 130 | 0.82% | -0.0012 | yes |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 1.5 | 150 | 10 | 139 | 0.47% | +0.0043 | yes | 16 | never | 1.07% | -0.0016 | **no** |
| per-step MLP | 0.1 | log-probability, τ 0.5, in-batch quantile | 2 | 150 | 11 | 126 | 0.27% | +0.0026 | yes | 14 | never | 1.25% | -0.0020 | **no** |
| per-step MLP | 0.1 | probability, τ 0.1, in-batch quantile | 0.1 | 150 | 10 | 135 | 0.63% | +0.0052 | yes | 11 | never | 1.08% | -0.0041 | **no** |
| per-step MLP | 0.1 | probability, τ 0.1, in-batch quantile | 0.25 | 150 | 10 | 135 | 0.57% | +0.0048 | yes | 10 | 143 | 0.78% | -0.0029 | yes |
| per-step MLP | 0.1 | probability, τ 0.1, in-batch quantile | 0.5 | 150 | 10 | 135 | 0.48% | +0.0042 | yes | 10 | never | 1.49% | -0.0057 | **no** |
| per-step MLP | 0.1 | probability, τ 0.1, in-batch quantile | 0.75 | 150 | 10 | 138 | 0.53% | +0.0048 | yes | 10 | never | 1.09% | -0.0042 | **no** |
| per-step MLP | 0.1 | probability, τ 0.1, in-batch quantile | 1 | 150 | 11 | 129 | 0.34% | +0.0033 | yes | 10 | never | 1.07% | -0.0042 | **no** |
| per-step MLP | 0.1 | probability, τ 0.1, in-batch quantile | 1.25 | 150 | 10 | 124 | 0.31% | +0.0030 | yes | 10 | never | 1.13% | -0.0045 | **no** |
| per-step MLP | 0.1 | probability, τ 0.1, in-batch quantile | 1.5 | 150 | 10 | 129 | 0.54% | +0.0054 | yes | 11 | never | 1.36% | -0.0054 | **no** |
| per-step MLP | 0.1 | probability, τ 0.1, in-batch quantile | 2 | 150 | 10 | 129 | 0.25% | +0.0026 | yes | 10 | 141 | 0.78% | -0.0031 | yes |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 0.1 | 150 | 10 | 129 | 0.66% | +0.0055 | yes | 10 | 10 | 0.11% | -0.0005 | yes |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 0.25 | 150 | 10 | 129 | 0.67% | +0.0056 | yes | 10 | 10 | 0.11% | -0.0005 | yes |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 0.5 | 150 | 10 | 129 | 0.68% | +0.0057 | yes | 10 | 10 | 0.11% | -0.0006 | yes |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 0.75 | 150 | 10 | 124 | 0.67% | +0.0056 | yes | 10 | 10 | 0.12% | -0.0006 | yes |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 1 | 150 | 10 | 123 | 0.60% | +0.0050 | yes | 10 | 10 | 0.10% | -0.0005 | yes |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 1.25 | 150 | 10 | 135 | 0.62% | +0.0052 | yes | 10 | 10 | 0.13% | -0.0007 | yes |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 1.5 | 150 | 10 | 135 | 0.65% | +0.0055 | yes | 10 | 10 | 0.11% | -0.0006 | yes |
| per-step MLP | 0.1 | probability, τ 1, in-batch quantile | 2 | 150 | 10 | 135 | 0.54% | +0.0046 | yes | 10 | 10 | 0.15% | -0.0007 | yes |
| per-step MLP | 0.2 | cross-entropy continued (control) |  | 150 | 10 | 129 | 0.22% | -0.0017 | yes | not trained | | | |  |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 0.1 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 13 | 108 | 0.00% | +0.0000 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 0.25 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 13 | 108 | 0.03% | +0.0000 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 0.5 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 13 | 109 | 0.02% | +0.0000 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 0.75 | 150 | 10 | 117 | 0.17% | +0.0014 | yes | 13 | 109 | 0.01% | +0.0000 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 1 | 150 | 10 | 117 | 0.17% | +0.0014 | yes | 13 | 109 | 0.00% | -0.0000 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 1.25 | 150 | 10 | 117 | 0.17% | +0.0014 | yes | 13 | 108 | 0.01% | -0.0000 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 1.5 | 150 | 10 | 117 | 0.18% | +0.0014 | yes | 13 | 109 | 0.03% | -0.0000 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, learned threshold | 2 | 150 | 10 | 101 | 0.18% | +0.0014 | yes | 13 | 108 | 0.02% | -0.0000 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, learned threshold | 0.1 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 15 | 142 | 0.07% | -0.0001 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, learned threshold | 0.25 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 15 | 142 | 0.10% | -0.0001 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, learned threshold | 0.5 | 150 | 10 | 117 | 0.17% | +0.0013 | yes | 15 | 142 | 0.10% | -0.0001 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, learned threshold | 0.75 | 150 | 10 | 117 | 0.17% | +0.0014 | yes | 15 | 142 | 0.02% | -0.0000 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, learned threshold | 1 | 150 | 10 | 117 | 0.17% | +0.0014 | yes | 15 | 142 | 0.10% | -0.0002 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, learned threshold | 1.25 | 150 | 10 | 117 | 0.18% | +0.0014 | yes | 15 | 142 | 0.07% | -0.0001 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, learned threshold | 1.5 | 150 | 10 | 117 | 0.18% | +0.0014 | yes | 15 | 142 | 0.02% | -0.0000 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, learned threshold | 2 | 150 | 10 | 101 | 0.18% | +0.0014 | yes | 15 | 142 | 0.07% | -0.0001 | yes |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 0.1 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 90 | 0.01% | -0.0001 | yes |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 0.25 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 90 | 0.01% | -0.0001 | yes |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 0.5 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 90 | 0.01% | -0.0001 | yes |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 0.75 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 90 | 0.01% | -0.0001 | yes |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 1 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 90 | 0.02% | -0.0001 | yes |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 1.25 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 90 | 0.02% | -0.0001 | yes |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 1.5 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 90 | 0.02% | -0.0001 | yes |
| per-step MLP | 0.2 | probability, τ 1, learned threshold | 2 | 150 | 10 | 117 | 0.16% | +0.0013 | yes | 10 | 90 | 0.01% | -0.0001 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.1 | 150 | 10 | 129 | 0.65% | +0.0054 | yes | 11 | 134 | 0.16% | +0.0001 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.25 | 150 | 10 | 123 | 0.66% | +0.0055 | yes | 11 | 134 | 0.20% | +0.0002 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.5 | 150 | 10 | 123 | 0.62% | +0.0052 | yes | 10 | 137 | 0.17% | +0.0001 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.75 | 150 | 10 | 135 | 0.59% | +0.0049 | yes | 12 | 133 | 0.00% | -0.0000 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 1 | 150 | 10 | 123 | 0.64% | +0.0054 | yes | 12 | 130 | 0.02% | -0.0000 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 1.25 | 150 | 10 | 135 | 0.57% | +0.0048 | yes | 11 | 127 | 0.33% | -0.0003 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 1.5 | 150 | 10 | 128 | 0.62% | +0.0053 | yes | 10 | 127 | 0.64% | -0.0006 | yes |
| per-step MLP | 0.2 | log-probability, τ 0.5, in-batch quantile | 2 | 150 | 10 | 135 | 0.54% | +0.0048 | yes | 10 | 133 | 0.11% | -0.0001 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, in-batch quantile | 0.1 | 150 | 10 | 123 | 0.65% | +0.0055 | yes | 11 | 140 | 0.16% | +0.0003 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, in-batch quantile | 0.25 | 150 | 10 | 138 | 0.54% | +0.0045 | yes | 12 | 144 | 0.22% | +0.0004 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, in-batch quantile | 0.5 | 150 | 10 | 129 | 0.56% | +0.0050 | yes | 10 | 139 | 0.37% | -0.0007 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, in-batch quantile | 0.75 | 150 | 10 | 124 | 0.44% | +0.0041 | yes | 11 | 150 | 0.69% | -0.0014 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, in-batch quantile | 1 | 150 | 10 | 123 | 0.43% | +0.0041 | yes | 15 | 143 | 0.40% | -0.0009 | yes |
| per-step MLP | 0.2 | probability, τ 0.1, in-batch quantile | 1.25 | 150 | 10 | 135 | 0.34% | +0.0034 | yes | 11 | never | 1.54% | -0.0035 | **no** |
| per-step MLP | 0.2 | probability, τ 0.1, in-batch quantile | 1.5 | 150 | 10 | 139 | 0.29% | +0.0030 | yes | 11 | never | 1.06% | -0.0025 | **no** |
| per-step MLP | 0.2 | probability, τ 0.1, in-batch quantile | 2 | 150 | 10 | 124 | 0.35% | +0.0037 | yes | 13 | 134 | 0.52% | -0.0013 | yes |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 0.1 | 150 | 10 | 129 | 0.65% | +0.0054 | yes | 10 | 88 | 0.01% | -0.0001 | yes |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 0.25 | 150 | 10 | 135 | 0.67% | +0.0056 | yes | 10 | 88 | 0.02% | +0.0001 | yes |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 0.5 | 150 | 10 | 135 | 0.67% | +0.0056 | yes | 10 | 88 | 0.01% | +0.0000 | yes |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 0.75 | 150 | 10 | 123 | 0.66% | +0.0055 | yes | 10 | 88 | 0.03% | -0.0001 | yes |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 1 | 150 | 10 | 135 | 0.53% | +0.0044 | yes | 10 | 88 | 0.05% | -0.0002 | yes |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 1.25 | 150 | 10 | 135 | 0.63% | +0.0054 | yes | 10 | 88 | 0.05% | -0.0002 | yes |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 1.5 | 150 | 10 | 135 | 0.58% | +0.0049 | yes | 10 | 10 | 0.07% | -0.0003 | yes |
| per-step MLP | 0.2 | probability, τ 1, in-batch quantile | 2 | 150 | 10 | 124 | 0.57% | +0.0050 | yes | 10 | 87 | 0.10% | -0.0005 | yes |
| 1-layer Transformer | 0.05 | cross-entropy continued (control) |  | 150 | 10 | 119 | 0.02% | +0.0001 | yes | not trained | | | |  |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, learned threshold | 0.1 | 150 | 10 | 127 | 0.58% | -0.0037 | yes | 10 | 127 | 0.08% | +0.0001 | yes |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, learned threshold | 0.25 | 150 | 10 | 127 | 0.58% | -0.0037 | yes | 10 | 127 | 0.12% | +0.0002 | yes |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, learned threshold | 0.5 | 150 | 10 | 127 | 0.59% | -0.0038 | yes | 10 | 127 | 0.07% | +0.0001 | yes |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, learned threshold | 0.75 | 150 | 10 | 127 | 0.60% | -0.0039 | yes | 10 | 127 | 0.03% | -0.0000 | yes |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, learned threshold | 1 | 150 | 10 | 127 | 0.62% | -0.0039 | yes | 10 | 127 | 0.08% | -0.0001 | yes |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, learned threshold | 1.25 | 150 | 10 | 127 | 0.63% | -0.0040 | yes | 10 | 127 | 0.12% | -0.0002 | yes |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, learned threshold | 1.5 | 150 | 10 | 127 | 0.64% | -0.0041 | yes | 10 | 127 | 0.07% | -0.0001 | yes |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, learned threshold | 2 | 150 | 10 | 127 | 0.67% | -0.0044 | yes | 10 | 127 | 0.02% | -0.0000 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, learned threshold | 0.1 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 113 | 0.15% | +0.0006 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, learned threshold | 0.25 | 150 | 10 | 127 | 0.58% | -0.0037 | yes | 10 | 95 | 0.19% | +0.0008 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, learned threshold | 0.5 | 150 | 10 | 127 | 0.58% | -0.0037 | yes | 10 | 95 | 0.22% | +0.0009 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, learned threshold | 0.75 | 150 | 10 | 127 | 0.58% | -0.0037 | yes | 10 | 95 | 0.18% | +0.0008 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, learned threshold | 1 | 150 | 10 | 127 | 0.59% | -0.0037 | yes | 10 | 115 | 0.20% | +0.0008 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, learned threshold | 1.25 | 150 | 10 | 127 | 0.59% | -0.0038 | yes | 10 | 95 | 0.18% | +0.0008 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, learned threshold | 1.5 | 150 | 10 | 127 | 0.59% | -0.0038 | yes | 10 | 95 | 0.24% | +0.0010 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, learned threshold | 2 | 150 | 10 | 127 | 0.60% | -0.0038 | yes | 10 | 95 | 0.09% | +0.0004 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, learned threshold | 0.1 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 10 | 0.02% | +0.0001 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, learned threshold | 0.25 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 10 | 0.02% | +0.0001 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, learned threshold | 0.5 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 10 | 0.02% | +0.0001 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, learned threshold | 0.75 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 10 | 0.02% | +0.0001 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, learned threshold | 1 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 10 | 0.02% | +0.0001 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, learned threshold | 1.25 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 10 | 0.02% | +0.0001 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, learned threshold | 1.5 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 10 | 0.02% | +0.0001 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, learned threshold | 2 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 10 | 0.02% | +0.0001 | yes |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, in-batch quantile | 0.1 | 150 | 10 | 130 | 0.45% | -0.0031 | yes | 15 | 127 | 0.65% | -0.0010 | yes |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, in-batch quantile | 0.25 | 150 | 10 | 130 | 0.41% | -0.0028 | yes | 10 | 127 | 0.41% | -0.0006 | yes |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, in-batch quantile | 0.5 | 150 | 10 | 130 | 0.45% | -0.0031 | yes | 10 | 127 | 0.61% | -0.0009 | yes |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, in-batch quantile | 0.75 | 150 | 10 | 130 | 0.29% | -0.0020 | yes | 10 | never | 1.03% | -0.0015 | **no** |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, in-batch quantile | 1 | 150 | 10 | 129 | 0.59% | -0.0041 | yes | 15 | 127 | 0.86% | -0.0013 | yes |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, in-batch quantile | 1.25 | 150 | 10 | 130 | 0.51% | -0.0036 | yes | 11 | 127 | 0.53% | -0.0008 | yes |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, in-batch quantile | 1.5 | 150 | 10 | 129 | 0.33% | -0.0024 | yes | 10 | never | 1.39% | -0.0022 | **no** |
| 1-layer Transformer | 0.05 | log-probability, τ 0.5, in-batch quantile | 2 | 150 | 12 | 129 | 0.38% | -0.0028 | yes | 17 | never | 1.31% | -0.0021 | **no** |
| 1-layer Transformer | 0.05 | probability, τ 0.1, in-batch quantile | 0.1 | 150 | 10 | 130 | 0.48% | -0.0032 | yes | 10 | 117 | 0.70% | -0.0030 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, in-batch quantile | 0.25 | 150 | 10 | 130 | 0.40% | -0.0027 | yes | 10 | 93 | 0.34% | -0.0014 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, in-batch quantile | 0.5 | 150 | 10 | 130 | 0.34% | -0.0024 | yes | 10 | never | 1.05% | -0.0044 | **no** |
| 1-layer Transformer | 0.05 | probability, τ 0.1, in-batch quantile | 0.75 | 150 | 10 | 130 | 0.36% | -0.0027 | yes | 10 | never | 1.04% | -0.0043 | **no** |
| 1-layer Transformer | 0.05 | probability, τ 0.1, in-batch quantile | 1 | 150 | 10 | 128 | 0.49% | -0.0037 | yes | 10 | 117 | 0.70% | -0.0029 | yes |
| 1-layer Transformer | 0.05 | probability, τ 0.1, in-batch quantile | 1.25 | 150 | 10 | 130 | 0.27% | -0.0021 | yes | 10 | never | 1.02% | -0.0043 | **no** |
| 1-layer Transformer | 0.05 | probability, τ 0.1, in-batch quantile | 1.5 | 150 | 10 | 128 | 0.45% | -0.0036 | yes | 10 | never | 1.45% | -0.0061 | **no** |
| 1-layer Transformer | 0.05 | probability, τ 0.1, in-batch quantile | 2 | 150 | 10 | 128 | 0.23% | -0.0020 | yes | 11 | never | 1.10% | -0.0046 | **no** |
| 1-layer Transformer | 0.05 | probability, τ 1, in-batch quantile | 0.1 | 150 | 10 | 130 | 0.45% | -0.0030 | yes | 10 | 10 | 0.06% | -0.0003 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, in-batch quantile | 0.25 | 150 | 10 | 130 | 0.45% | -0.0031 | yes | 10 | 10 | 0.06% | -0.0003 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, in-batch quantile | 0.5 | 150 | 10 | 130 | 0.45% | -0.0031 | yes | 10 | 10 | 0.06% | -0.0003 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, in-batch quantile | 0.75 | 150 | 10 | 130 | 0.46% | -0.0031 | yes | 10 | 10 | 0.06% | -0.0003 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, in-batch quantile | 1 | 150 | 10 | 130 | 0.44% | -0.0030 | yes | 10 | 10 | 0.07% | -0.0003 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, in-batch quantile | 1.25 | 150 | 10 | 130 | 0.44% | -0.0030 | yes | 10 | 10 | 0.06% | -0.0003 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, in-batch quantile | 1.5 | 150 | 10 | 130 | 0.38% | -0.0026 | yes | 10 | 10 | 0.06% | -0.0003 | yes |
| 1-layer Transformer | 0.05 | probability, τ 1, in-batch quantile | 2 | 150 | 10 | 129 | 0.44% | -0.0030 | yes | 10 | 10 | 0.07% | -0.0004 | yes |
| 1-layer Transformer | 0.1 | cross-entropy continued (control) |  | 150 | 10 | 119 | 0.02% | +0.0001 | yes | not trained | | | |  |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 0.1 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 127 | 0.43% | -0.0004 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 0.25 | 150 | 10 | 127 | 0.58% | -0.0037 | yes | 10 | 127 | 0.45% | -0.0004 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 0.5 | 150 | 10 | 127 | 0.58% | -0.0037 | yes | 10 | 127 | 0.51% | -0.0005 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 0.75 | 150 | 10 | 127 | 0.58% | -0.0037 | yes | 10 | 127 | 0.55% | -0.0005 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 1 | 150 | 10 | 127 | 0.58% | -0.0037 | yes | 10 | 127 | 0.66% | -0.0007 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 1.25 | 150 | 10 | 127 | 0.58% | -0.0037 | yes | 10 | 127 | 0.67% | -0.0007 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 1.5 | 150 | 10 | 127 | 0.59% | -0.0037 | yes | 10 | 127 | 0.65% | -0.0007 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, learned threshold | 2 | 150 | 10 | 127 | 0.59% | -0.0038 | yes | 10 | 127 | 0.62% | -0.0006 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, learned threshold | 0.1 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 11 | 149 | 0.95% | -0.0025 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, learned threshold | 0.25 | 150 | 10 | 127 | 0.58% | -0.0037 | yes | 11 | 149 | 0.93% | -0.0025 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, learned threshold | 0.5 | 150 | 10 | 127 | 0.58% | -0.0037 | yes | 11 | 149 | 0.93% | -0.0025 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, learned threshold | 0.75 | 150 | 10 | 127 | 0.58% | -0.0037 | yes | 10 | never | 1.05% | -0.0028 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 0.1, learned threshold | 1 | 150 | 10 | 127 | 0.58% | -0.0037 | yes | 10 | never | 1.12% | -0.0030 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 0.1, learned threshold | 1.25 | 150 | 10 | 127 | 0.58% | -0.0037 | yes | 10 | never | 1.17% | -0.0032 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 0.1, learned threshold | 1.5 | 150 | 10 | 127 | 0.59% | -0.0037 | yes | 10 | never | 1.23% | -0.0034 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 0.1, learned threshold | 2 | 150 | 10 | 127 | 0.59% | -0.0038 | yes | 10 | never | 1.18% | -0.0033 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 0.1 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 10 | 0.10% | -0.0005 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 0.25 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 10 | 0.10% | -0.0005 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 0.5 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 10 | 0.10% | -0.0005 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 0.75 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 10 | 0.10% | -0.0005 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 1 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 10 | 0.10% | -0.0005 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 1.25 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 10 | 0.10% | -0.0005 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 1.5 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 10 | 0.10% | -0.0005 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, learned threshold | 2 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 10 | 0.09% | -0.0005 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.1 | 150 | 10 | 130 | 0.46% | -0.0031 | yes | 15 | 127 | 0.87% | -0.0009 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.25 | 150 | 10 | 130 | 0.45% | -0.0030 | yes | 15 | 127 | 0.94% | -0.0010 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.5 | 150 | 10 | 130 | 0.47% | -0.0032 | yes | 15 | 127 | 0.70% | -0.0008 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 0.75 | 150 | 10 | 130 | 0.44% | -0.0030 | yes | 10 | 126 | 0.94% | -0.0010 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 1 | 150 | 10 | 130 | 0.38% | -0.0027 | yes | 16 | never | 1.05% | -0.0012 | **no** |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 1.25 | 150 | 12 | 130 | 0.39% | -0.0027 | yes | 11 | never | 1.13% | -0.0013 | **no** |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 1.5 | 150 | 10 | 130 | 0.34% | -0.0024 | yes | 10 | 127 | 0.83% | -0.0010 | yes |
| 1-layer Transformer | 0.1 | log-probability, τ 0.5, in-batch quantile | 2 | 150 | 10 | 129 | 0.29% | -0.0022 | yes | 10 | 126 | 0.86% | -0.0010 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, in-batch quantile | 0.1 | 150 | 10 | 130 | 0.48% | -0.0033 | yes | 18 | never | 1.32% | -0.0038 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 0.1, in-batch quantile | 0.25 | 150 | 10 | 130 | 0.38% | -0.0026 | yes | 17 | never | 1.04% | -0.0030 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 0.1, in-batch quantile | 0.5 | 150 | 10 | 129 | 0.36% | -0.0027 | yes | 10 | never | 1.17% | -0.0035 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 0.1, in-batch quantile | 0.75 | 150 | 10 | 129 | 0.63% | -0.0049 | yes | 10 | never | 1.69% | -0.0053 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 0.1, in-batch quantile | 1 | 150 | 10 | 129 | 0.29% | -0.0024 | yes | 11 | never | 1.26% | -0.0040 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 0.1, in-batch quantile | 1.25 | 150 | 10 | 130 | 0.37% | -0.0031 | yes | 12 | never | 1.58% | -0.0051 | **no** |
| 1-layer Transformer | 0.1 | probability, τ 0.1, in-batch quantile | 1.5 | 150 | 10 | 130 | 0.58% | -0.0050 | yes | 11 | 148 | 0.69% | -0.0022 | yes |
| 1-layer Transformer | 0.1 | probability, τ 0.1, in-batch quantile | 2 | 150 | 10 | 130 | 0.49% | -0.0045 | yes | 10 | 135 | 0.43% | -0.0014 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 0.1 | 150 | 10 | 130 | 0.45% | -0.0030 | yes | 10 | 10 | 0.17% | -0.0008 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 0.25 | 150 | 10 | 130 | 0.44% | -0.0030 | yes | 10 | 10 | 0.18% | -0.0009 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 0.5 | 150 | 10 | 130 | 0.41% | -0.0028 | yes | 10 | 10 | 0.16% | -0.0008 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 0.75 | 150 | 10 | 130 | 0.51% | -0.0035 | yes | 10 | 10 | 0.17% | -0.0008 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 1 | 150 | 10 | 130 | 0.42% | -0.0029 | yes | 10 | 10 | 0.19% | -0.0009 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 1.25 | 150 | 10 | 130 | 0.36% | -0.0025 | yes | 10 | 10 | 0.23% | -0.0011 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 1.5 | 150 | 10 | 130 | 0.35% | -0.0024 | yes | 10 | 10 | 0.15% | -0.0007 | yes |
| 1-layer Transformer | 0.1 | probability, τ 1, in-batch quantile | 2 | 150 | 10 | 130 | 0.37% | -0.0026 | yes | 10 | 10 | 0.11% | -0.0005 | yes |
| 1-layer Transformer | 0.2 | cross-entropy continued (control) |  | 150 | 10 | 119 | 0.02% | +0.0001 | yes | not trained | | | |  |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 0.1 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 126 | 0.58% | -0.0004 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 0.25 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 126 | 0.58% | -0.0004 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 0.5 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 126 | 0.61% | -0.0004 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 0.75 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 126 | 0.57% | -0.0004 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 1 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 126 | 0.59% | -0.0004 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 1.25 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 126 | 0.57% | -0.0004 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 1.5 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 126 | 0.58% | -0.0004 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, learned threshold | 2 | 150 | 10 | 127 | 0.57% | -0.0036 | yes | 10 | 126 | 0.52% | -0.0004 | yes |
| 1-layer Transformer | 0.2 | probability, τ 0.1, learned threshold | 0.1 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 11 | never | 1.38% | -0.0014 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 0.1, learned threshold | 0.25 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 11 | never | 1.38% | -0.0014 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 0.1, learned threshold | 0.5 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 11 | never | 1.48% | -0.0015 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 0.1, learned threshold | 0.75 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 11 | never | 1.39% | -0.0014 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 0.1, learned threshold | 1 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 11 | never | 1.39% | -0.0014 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 0.1, learned threshold | 1.25 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 11 | never | 1.30% | -0.0013 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 0.1, learned threshold | 1.5 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 11 | never | 1.34% | -0.0014 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 0.1, learned threshold | 2 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 11 | never | 1.22% | -0.0012 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 0.1 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 91 | 0.23% | -0.0010 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 0.25 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 91 | 0.23% | -0.0010 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 0.5 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 91 | 0.23% | -0.0010 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 0.75 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 91 | 0.23% | -0.0010 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 1 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 91 | 0.23% | -0.0010 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 1.25 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 91 | 0.23% | -0.0010 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 1.5 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 91 | 0.23% | -0.0010 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, learned threshold | 2 | 150 | 10 | 127 | 0.57% | -0.0037 | yes | 10 | 91 | 0.23% | -0.0010 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.1 | 150 | 10 | 130 | 0.45% | -0.0030 | yes | 10 | 126 | 0.33% | -0.0002 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.25 | 150 | 10 | 130 | 0.43% | -0.0029 | yes | 10 | 126 | 0.37% | -0.0003 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.5 | 150 | 10 | 129 | 0.45% | -0.0030 | yes | 10 | 126 | 0.42% | -0.0003 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 0.75 | 150 | 10 | 130 | 0.41% | -0.0028 | yes | 10 | 127 | 0.30% | -0.0002 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 1 | 150 | 10 | 130 | 0.30% | -0.0021 | yes | 10 | 126 | 0.45% | -0.0003 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 1.25 | 150 | 10 | 130 | 0.43% | -0.0030 | yes | 10 | 121 | 0.66% | -0.0005 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 1.5 | 150 | 10 | 130 | 0.40% | -0.0028 | yes | 12 | 126 | 0.52% | -0.0004 | yes |
| 1-layer Transformer | 0.2 | log-probability, τ 0.5, in-batch quantile | 2 | 150 | 10 | 130 | 0.47% | -0.0033 | yes | 10 | 126 | 0.53% | -0.0004 | yes |
| 1-layer Transformer | 0.2 | probability, τ 0.1, in-batch quantile | 0.1 | 150 | 10 | 130 | 0.40% | -0.0027 | yes | 12 | 144 | 0.72% | -0.0009 | yes |
| 1-layer Transformer | 0.2 | probability, τ 0.1, in-batch quantile | 0.25 | 150 | 10 | 130 | 0.48% | -0.0033 | yes | 10 | 144 | 0.36% | -0.0004 | yes |
| 1-layer Transformer | 0.2 | probability, τ 0.1, in-batch quantile | 0.5 | 150 | 10 | 130 | 0.46% | -0.0033 | yes | 10 | never | 1.41% | -0.0018 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 0.1, in-batch quantile | 0.75 | 150 | 12 | 130 | 0.27% | -0.0020 | yes | 11 | never | 1.08% | -0.0015 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 0.1, in-batch quantile | 1 | 150 | 10 | 129 | 0.61% | -0.0047 | yes | 25 | 130 | 0.98% | -0.0015 | yes |
| 1-layer Transformer | 0.2 | probability, τ 0.1, in-batch quantile | 1.25 | 150 | 10 | 129 | 0.04% | -0.0003 | yes | 19 | never | 2.53% | -0.0040 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 0.1, in-batch quantile | 1.5 | 150 | 10 | 130 | 0.36% | -0.0030 | yes | 18 | never | 1.40% | -0.0023 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 0.1, in-batch quantile | 2 | 150 | 10 | 130 | 0.18% | -0.0016 | yes | 13 | never | 1.27% | -0.0022 | **no** |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 0.1 | 150 | 10 | 130 | 0.44% | -0.0030 | yes | 10 | 90 | 0.15% | -0.0007 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 0.25 | 150 | 10 | 130 | 0.41% | -0.0028 | yes | 10 | 90 | 0.17% | -0.0007 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 0.5 | 150 | 10 | 130 | 0.38% | -0.0026 | yes | 10 | 89 | 0.21% | -0.0009 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 0.75 | 150 | 10 | 129 | 0.53% | -0.0037 | yes | 10 | 88 | 0.15% | -0.0007 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 1 | 150 | 12 | 130 | 0.22% | -0.0015 | yes | 10 | 90 | 0.18% | -0.0008 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 1.25 | 150 | 10 | 130 | 0.50% | -0.0035 | yes | 10 | 88 | 0.16% | -0.0007 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 1.5 | 150 | 10 | 130 | 0.49% | -0.0035 | yes | 10 | 87 | 0.15% | -0.0007 | yes |
| 1-layer Transformer | 0.2 | probability, τ 1, in-batch quantile | 2 | 150 | 10 | 128 | 0.56% | -0.0041 | yes | 10 | 86 | 0.10% | -0.0004 | yes |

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
