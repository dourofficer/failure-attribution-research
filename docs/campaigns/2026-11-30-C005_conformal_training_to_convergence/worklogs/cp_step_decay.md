# cp_step_decay

## 2026-12-01: Step-decayed learning rate, late drops

[RESEARCHER], 2026-12-01: "go for late drop, test". The 500-epoch baseline never met the 1% rule and its validation top-1 kept falling (0.423 at epoch 17 to 0.343 over epochs 451 to 500 for the MLP), so a learning rate that drops in steps is tested, as in the DPSM code (`MultiStepLR`).

```
Run:      cross-entropy from scratch, 200 epochs, per-step MLP (input dropout 0.3) and 1-layer Transformer (weight decay 0.5, input dropout 0.3), learning rate 1e-3 until epoch 100, 1e-4 until epoch 150, 1e-5 after
Command:  PROCS_PER_GPU=2 bash scripts/experiments/c005_conformal_training_to_convergence/cp_step_decay/script.sh
Needs:    1 H100 on node06, ~5 min (Slurm job 1131028, which runs the smoke first)
Writes:   assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/
Smoke:    run in the same job before the real run; the real run starts only if it passes
Resume:   yes, skips finished runs
Decides:  pass if the training loss changes by less than 1% over the last 10% of epochs and validation top-1 does not drift after the second drop; then this schedule is used for the reruns of the baseline, the learning curve and the grid
```

### Result (2026-12-01, job 1131028, finished)

What was run: the card above, after a passing smoke in the same job; 2 minutes on 1 H100. Jobs 1131025 to 1131027 failed within seconds on the run-count check of the script copied from the baseline (it expected 3 scorers); no training was affected. Artifacts checked: `.ce.done`, `.report.done`, `.done`, two runs of 200 epochs with `schedule: step`, `lr_milestones: [100, 150]`; `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/results.md`, `results.json`, `plots/`.

| Scorer | Training loss, epochs 161–180 → 181–200 | Change, last 10% | 1% rule | Validation top-1, epochs 151–160 / 161–180 / 181–200 | Validation loss, same windows | Validation set size α = 0.1, same windows |
| --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 0.7041 → 0.7026 | −0.0015 (0.21%) | met, from epoch 187 | 0.379 / 0.383 / 0.383 | 3.030 / 3.036 / 3.050 | 0.544 / 0.543 / 0.541 |
| 1-layer Transformer | 0.5235 → 0.5163 | −0.0072 (1.38%) | not met | 0.407 / 0.407 / 0.408 | 2.991 / 2.998 / 3.016 | 0.502 / 0.500 / 0.504 |

Test relative set size, best (lowest validation loss, epoch 10 and 7, unchanged from the baseline because the first 100 epochs are identical) against last, at α = 0.05 / 0.1 / 0.2: per-step MLP 0.562 / 0.426 / 0.275 against 0.636 / 0.523 / 0.347; 1-layer Transformer 0.533 / 0.419 / 0.255 against 0.625 / 0.497 / 0.323. Top-1 best / last: 0.400 / 0.374 and 0.407 / 0.390.

**Insight.** After the second drop the validation curves are flat for both scorers (top-1 moves by 0.001 to 0.004 over the last 50 epochs, against a fall of 0.01 per 50 epochs at constant rate). The MLP meets the 1% rule. The Transformer misses it narrowly: its training loss still drifts by 0.007 over the last 20 epochs at rate 1e-5. The frozen model is the overfit one of epoch 100 to 150: the last epoch is 0.08 to 0.10 worse than the best at α = 0.1.

**Rules out.** A constant learning rate as the cause of the drifting validation top-1 being unavoidable; the step schedule changing the best checkpoint.

**For the campaign's question.** A step-decayed rate gives a "last" checkpoint that is stable on validation, so the grid's last-epoch start can be defined; whether the Transformer's 1.38% counts as converged, or a third drop is added, is for [RESEARCHER].

## 2026-12-01: The same schedule shape over 1,000 epochs

[RESEARCHER], 2026-12-01: test 1e-3 → 1e-4 → 1e-5 with drops at 50% and 75% of 1,000 epochs. Two arms are added to the config (`ce_mlp_1000`, `ce_transformer_1000`, drops at epochs 500 and 750, everything else as the 200-epoch arms); the 200-epoch runs above stay on disk and are not retrained.

```
Run:      cross-entropy from scratch for 1,000 epochs, per-step MLP and 1-layer Transformer, learning rate 1e-3 until epoch 500, 1e-4 until 750, 1e-5 after
Command:  PROCS_PER_GPU=1 bash scripts/experiments/c005_conformal_training_to_convergence/cp_step_decay/script.sh
Needs:    2 H100 on node06, ~15 min (Slurm job 1131030)
Writes:   assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_mlp_1000/, ce_transformer_1000/, and the report files
Smoke:    not rerun for the two new arms; same code path as the 200-epoch arms, which passed
Resume:   yes, skips finished runs
Decides:  pass if the training loss changes by less than 1% over the last 10% of epochs and validation top-1 does not drift after the second drop
```

### Result (2026-12-01, job 1131030)

What was run: the card above; both runs trained 1,000 epochs in about 15 minutes on 2 H100. The Slurm job ended FAILED after training and after the report had been written, because `script.sh` checked for exactly 2 runs in `results.json` and found 4; the check now counts the arms of the config, and the report stage was rerun on the login node (`GPUS=cpu`, training skipped). Artifacts checked: `.ce.done`, `.report.done`, `.done`; 20 weight files `ep0050` to `ep1000` per run; `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/results.md`, `results.json`, three figures in `plots/`.

Means over epoch windows (drops after epochs 500 and 750):

| Scorer | Quantity | 11–30 | 401–500 | 651–750 | 751–800 | 801–900 | 901–1000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | training loss | 1.653 | 0.516 | 0.285 | 0.270 | 0.263 | 0.259 |
| per-step MLP | validation loss | 2.011 | 3.279 | 3.937 | 3.965 | 3.999 | 4.032 |
| per-step MLP | validation top-1 | 0.411 | 0.349 | 0.336 | 0.337 | 0.335 | 0.337 |
| per-step MLP | validation relative set size, α = 0.1 | 0.465 | 0.533 | 0.539 | 0.535 | 0.534 | 0.539 |
| 1-layer Transformer | training loss | 1.452 | 0.762 | 0.341 | 0.301 | 0.286 | 0.276 |
| 1-layer Transformer | validation loss | 2.064 | 2.854 | 3.628 | 3.672 | 3.733 | 3.775 |
| 1-layer Transformer | validation top-1 | 0.419 | 0.373 | 0.376 | 0.380 | 0.380 | 0.379 |
| 1-layer Transformer | validation relative set size, α = 0.1 | 0.454 | 0.478 | 0.481 | 0.482 | 0.477 | 0.481 |

Training-loss change over the last 10% of epochs: MLP −0.0046 (1.75%), Transformer −0.0096 (3.37%); the 1% rule is not met by either. Test relative set size at α = 0.05 / 0.1 / 0.2, best (lowest validation loss, epoch 10 and 7) against last: MLP 0.562 / 0.426 / 0.275 against 0.641 / 0.526 / 0.364; Transformer 0.533 / 0.419 / 0.255 against 0.643 / 0.510 / 0.316. Test top-1 best / last: MLP 0.400 / 0.357, Transformer 0.407 / 0.387.

**Insight.** After the second drop the validation top-1 and the validation set size are flat (MLP 0.335 to 0.337 and 0.534 to 0.539; Transformer 0.379 to 0.380 and 0.477 to 0.482), so the predictions have stopped changing. The training loss still creeps (0.270 → 0.259 and 0.301 → 0.276 over the last 250 epochs) and the validation loss still rises slightly, which is the model growing more confident on the same ranking; the relative rule fails because the loss is small. Each drop itself causes a jump in memorisation: the first drop takes the MLP's training loss from 0.52 to 0.29 and its validation loss from 3.28 to 3.94. Compared with the 200-epoch version, the longer schedule is further from the rule (1.75% and 3.37% against 0.21% and 1.38%).

**Rules out.** A longer step schedule as the way to meet the 1% rule: 1,000 epochs with drops at 500 and 750 is worse on the rule than 200 epochs with drops at 100 and 150, and its last checkpoint is no better (test relative set size at α = 0.1: 0.526 and 0.510).

**For the campaign's question.** The stable quantities are the validation top-1 and set size after the second drop, not the training loss under a relative rule. The shorter schedule (200 epochs, drops at 100 and 150) gives the same flat validation curves at a fifth of the cost and remains the candidate for the baseline; the convergence criterion needs [RESEARCHER]'s word.

## 2026-12-01: The same schedule shape over 500 epochs

[RESEARCHER], 2026-12-01: repeat the runs with the suggested configuration at 500 epochs. Two arms are added (`ce_mlp_500`, `ce_transformer_500`): drops at epochs 250 and 375 (50% and 75%, Claude's reading of the request), everything else as the other arms. The 200- and 1,000-epoch runs stay on disk.

```
Run:      cross-entropy from scratch for 500 epochs, per-step MLP and 1-layer Transformer, learning rate 1e-3 until epoch 250, 1e-4 until 375, 1e-5 after
Command:  PROCS_PER_GPU=1 bash scripts/experiments/c005_conformal_training_to_convergence/cp_step_decay/script.sh
Needs:    2 H100 on node06, ~8 min
Writes:   assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/ce_mlp_500/, ce_transformer_500/, and the report files
Smoke:    not rerun for the two new arms; same code path as the other arms
Resume:   yes, skips finished runs
Decides:  pass if the training loss changes by less than 1% over the last 10% of epochs and validation top-1 does not drift after the second drop
```

### Result (2026-12-01, job 1131034, completed)

What was run: the card above; both runs trained 500 epochs in about 4 minutes on 2 H100. Artifacts checked: `.ce.done`, `.report.done`, `.done`; six runs in `assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/results.md` and `results.json`; figures in `plots/`.

Means over epoch windows (drops after epochs 250 and 375):

| Scorer | Quantity | 11–30 | 201–250 | 326–375 | 376–400 | 401–450 | 451–500 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | training loss | 1.653 | 0.656 | 0.410 | 0.397 | 0.384 | 0.380 |
| per-step MLP | validation top-1 | 0.411 | 0.359 | 0.361 | 0.360 | 0.363 | 0.361 |
| per-step MLP | validation relative set size, α = 0.1 | 0.465 | 0.526 | 0.524 | 0.526 | 0.519 | 0.519 |
| 1-layer Transformer | training loss | 1.452 | 0.820 | 0.411 | 0.374 | 0.364 | 0.352 |
| 1-layer Transformer | validation top-1 | 0.419 | 0.382 | 0.383 | 0.381 | 0.385 | 0.384 |
| 1-layer Transformer | validation relative set size, α = 0.1 | 0.454 | 0.475 | 0.482 | 0.491 | 0.488 | 0.488 |

The three schedule lengths side by side (drops at 50% and 75%), training-loss change over the last 10% of epochs and test relative set size at α = 0.1, best / last:

| Scorer | 200 epochs | 500 epochs | 1,000 epochs |
| --- | --- | --- | --- |
| per-step MLP, loss change | −0.0015 (0.21%), rule met | −0.0042 (1.10%) | −0.0046 (1.75%) |
| 1-layer Transformer, loss change | −0.0072 (1.38%) | −0.0117 (3.20%) | −0.0096 (3.37%) |
| per-step MLP, test set size | 0.426 / 0.523 | 0.426 / 0.526 | 0.426 / 0.526 |
| 1-layer Transformer, test set size | 0.419 / 0.497 | 0.419 / 0.492 | 0.419 / 0.510 |

**Insight.** The three lengths give the same picture: the best checkpoint is identical (epoch 10 and 7), validation top-1 and set size are flat after the second drop, and the last checkpoint's test set size is the same within 0.02 (MLP 0.523 to 0.526, Transformer 0.492 to 0.510). The 1% rule is met only by the MLP at 200 epochs; the longer the phase at 1e-3, the lower the loss at the drop and the larger the relative creep afterwards.

**Rules out.** 500 epochs as an improvement over 200 with this schedule shape, on the convergence rule or on any reported number.

**For the campaign's question.** Schedule length between 200 and 1,000 epochs does not change what the grid would start from; 200 epochs with drops at 100 and 150 is the cheapest of three equivalent choices.
