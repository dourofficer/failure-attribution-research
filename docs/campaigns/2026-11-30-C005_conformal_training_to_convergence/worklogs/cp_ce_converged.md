# Worklog: `cp_ce_converged`

## 2026-11-30, run 1 (inside holder allocation, Slurm job 1130964)

```
Run:      Cross-entropy baseline for 200 epochs on raw standardised activations, for the per-step MLP, the 1-layer Transformer and the linear probe; keeps the last epoch and the best validation epoch at each α (logits and weights), which are the start checkpoints of the weight grid
Command:  GPUS="0" PROCS_PER_GPU=3 bash scripts/experiments/c005_conformal_training_to_convergence/cp_ce_converged/script.sh
Needs:    1 A100 on node02, ~0.15 hours
Writes:   assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/
Smoke:    passed, 96 traces, 3 runs of 12 epochs, under 1 minute, 1 card
Resume:   yes, skips finished runs
Decides:  None
```

Launched under `Launch: auto` ([RESEARCHER], 2026-11-30). Epochs cut from 300 to 200 by [RESEARCHER] after the pilot.

**What was run.** 3 runs of 200 epochs on card 0, about 5 minutes. Markers `.ce.done`, `.report.done`, `.done` present; 12 weight files (3 scorers × last epoch and best epoch at α = 0.05, 0.1, 0.2), 3 figures. Qwen3.5-9B layer 24, raw standardised activations, all 10,000 training traces, one seed.

**Result** (`assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/results.md`; figures `plots/training_curves.png`, `plots/step_losses.png`, `plots/best_vs_last.png`). Test relative set size at α = 0.05 / 0.1 / 0.2, best validation epoch against epoch 200:

| Scorer | Best epoch (epochs 2 to 6; linear probe 5 to 18) | Last epoch (200) |
| --- | --- | --- |
| per-step MLP | 0.597 / 0.459 / 0.264 | 0.732 / 0.611 / 0.407 |
| 1-layer Transformer | 0.574 / 0.450 / 0.297 | 0.725 / 0.615 / 0.398 |
| linear probe | 0.621 / 0.456 / 0.284 | 0.628 / 0.487 / 0.308 |

Test top-1, best (at α = 0.1) against last: MLP 0.408 against 0.321, Transformer 0.404 against 0.352, linear probe 0.365 against 0.337. Coverage on test is 0.776 to 0.949 against targets 0.8 / 0.9 / 0.95. At the last epoch the soft set size on log-probabilities (τ 0.5) matches the real test size within 0.002 for the non-linear scorers; the two probability losses read 0.54 and 0.51 whatever the real size is (0.40 to 0.73).

**Insight.** The pilot's picture holds at 200 epochs: the non-linear scorers are best after 2 to 6 epochs and lose 0.10 to 0.15 of relative set size by the time the training loss is flat. At the best epoch the three scorers are within 0.01 of each other at α = 0.1 (0.459, 0.450, 0.456), so the linear probe matches the MLP and the Transformer there; at the last epoch the linear probe is the best of the three by 0.09 to 0.13. The best-epoch numbers equal the C004 reference on 128 PCA dimensions (0.586 / 0.452 / 0.307) within 0.01 at α = 0.05 and 0.1, and are 0.01 to 0.04 lower at α = 0.2.

**Rules out.** A converged cross-entropy model as a good baseline for these two non-linear scorers at these settings: converged means memorised, with sets 0.10 to 0.15 larger than at epoch 2 to 6. A non-linear per-step scorer or one attention layer as a source of gain over a linear probe under cross-entropy at the best epoch (differences within 0.01 at α = 0.1, one seed).

**For the campaign's question.** The grid's last-epoch start is the memorised model (test 0.61 at α = 0.1); the reference to beat is the best-epoch number of this table (0.46 at α = 0.1), not the control alone.

## 2026-11-30: Rerun with the settings decided on 2026-11-30

The outputs of the first run (old settings, best epoch chosen by validation set size) were moved to `/export/home3/thanhdo/scratch/c005_superseded/old_settings_2026-11-30/cp_ce_converged/`; the numbers of the entry above refer to that folder. Changes: per-step MLP with input dropout 0.5 (weight decay 0.1), 1-layer Transformer with weight decay 0.5 and input dropout 0.3, linear probe unchanged; the best epoch is the one with the lowest validation classification loss, with the best validation top-1 and the best validation set size kept as secondary rows.

```
Run:      cross-entropy baseline of the three scorers, 200 epochs, per-scorer regularisation, best epoch by validation classification loss
Command:  PROCS_PER_GPU=4 bash scripts/experiments/c005_conformal_training_to_convergence/cp_ce_converged/script.sh
Needs:    4 H100 on node06, ~10 min
Writes:   assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/
Smoke:    passed, 16 validation traces, 31 s, 1 H100
Resume:   yes, skips finished runs
Decides:  None; gives the starting weights of the grid
```

Launched 2026-11-30 as part of Slurm job 1131011 (`sbatch -p PH100q -w node06 --gres=gpu:4 -c 32 --mem=64G -t 12:00:00 /export/home3/thanhdo/scratch/c005_logs/c005_chain.sh`), which runs the baseline, the learning curve, the grid from the last-epoch start and the grid from the best start one after another with `PROCS_PER_GPU=4`; log `/export/home3/thanhdo/scratch/c005_logs/c005_chain-1131011.out`.

### Result (2026-11-30, job 1131011, finished)

What was run: the card above, on 4 H100 of node06, in about 3 minutes. Artifacts checked: three runs with `.ce.done`, `.report.done`, `.done`; `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/results.md`, `results.json`, `plots/`.

Test relative set size, best (lowest validation classification loss) against last epoch, one seed:

| Scorer | Best epoch | α = 0.05 best / last | α = 0.1 best / last | α = 0.2 best / last | Top-1 best / last |
| --- | --- | --- | --- | --- | --- |
| per-step MLP, input dropout 0.5 | 10 | 0.594 / 0.615 | 0.443 / 0.466 | 0.278 / 0.309 | 0.403 / 0.387 |
| 1-layer Transformer, weight decay 0.5, input dropout 0.3 | 7 | 0.533 / 0.626 | 0.419 / 0.486 | 0.255 / 0.327 | 0.407 / 0.357 |
| linear probe | 9 | 0.622 / 0.628 | 0.479 / 0.487 | 0.284 / 0.308 | 0.365 / 0.337 |

Test coverage is within 0.016 of the target except the linear probe at α = 0.05 (0.934).

**Insight.** Regularisation closes most of the gap between the best and the last epoch: at α = 0.1 it was 0.152 (MLP) and 0.165 (Transformer) in the first run and is now 0.023 and 0.067. The Transformer at its lowest-validation-loss epoch gives the smallest sets so far in this campaign (0.419 at α = 0.1, against 0.450 without input dropout). Lowest validation loss falls early (epoch 7 to 10), while the highest validation top-1 comes later (epoch 20 to 38) with no smaller sets. The MLP's training loss is still drifting down at epoch 200 (2.1% over the last 10% of epochs), so its last epoch is "late", not strictly converged.

**Rules out.** Rerunning the cross-entropy baseline without input dropout; choosing the baseline checkpoint by validation top-1 as a way to smaller sets (0.456 and 0.436 at α = 0.1 against 0.443 and 0.419 by validation loss).

**For the campaign's question.** The grid now has two starts that differ less than before: a last epoch that is 0.02 to 0.07 worse than the best one, instead of 0.15. Any gain of a set-size loss from the last-epoch start must exceed that recoverable gap to count as more than undoing overfitting.

## 2026-11-30: Rerun with longer training and a checkpoint every 50 epochs

[RESEARCHER], 2026-11-30, because the per-step MLP had not met the 1% rule at 200 epochs: 500 epochs for the per-step MLP, 400 for the 1-layer Transformer, weights saved every 50 epochs (`<tag>.ep<NNNN>.pt`); the linear probe stays at 200. Everything else as in the entry above, whose outputs were moved to `/export/home3/thanhdo/scratch/c005_superseded/baseline_200ep_2026-11-30/cp_ce_converged/`.

```
Run:      cross-entropy baseline, per-step MLP 500 epochs, 1-layer Transformer 400, linear probe 200, weights every 50 epochs
Command:  PROCS_PER_GPU=1 bash scripts/experiments/c005_conformal_training_to_convergence/cp_ce_converged/script.sh
Needs:    3 H100 on node06, ~10 min
Writes:   assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/
Smoke:    run first in the same job (job 1131021); the real run starts only if it passes
Resume:   yes, skips finished runs
Decides:  None; whether each scorer meets the 1% convergence rule, and the starting weights of the grid
```

Launched 2026-11-30 as Slurm job 1131021 (`sbatch -p PH100q -w node06 --gres=gpu:3 -c 12 --mem=32G -t 2:00:00 /export/home3/thanhdo/scratch/c005_logs/c005_baseline.sh`).

### Result (2026-11-30, job 1131021, finished in 4 minutes)

Artifacts checked: `.ce.done`, `.report.done`, `.done`; 22 periodic weight files (10 for the per-step MLP, 8 for the 1-layer Transformer, 4 for the linear probe); `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/results.md`, `results.json`, `plots/`. The smoke in the same job passed.

| Scorer | Epochs | Rel. change of training loss, last 10% | 1% rule | Best epoch (lowest validation loss) | Test rel. size α = 0.05 best / last | α = 0.1 best / last | α = 0.2 best / last | Top-1 best / last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 500 | 2.03% (−0.021) | not met | 10 | 0.594 / 0.631 | 0.443 / 0.464 | 0.278 / 0.312 | 0.403 / 0.391 |
| 1-layer Transformer | 400 | 0.40% (+0.003) | met, stays from epoch 388 | 7 | 0.533 / 0.620 | 0.419 / 0.459 | 0.255 / 0.310 | 0.407 / 0.377 |
| linear probe | 200 | 0.12% | met from epoch 18 | 9 | 0.622 / 0.628 | 0.479 / 0.487 | 0.284 / 0.308 | 0.365 / 0.337 |

Means over the 50 epochs before epoch 100 / 200 / 300 / 400 / 500, per-step MLP: training loss 1.490 / 1.237 / 1.125 / 1.066 / 1.023; validation loss 2.154 / 2.391 / 2.502 / 2.554 / 2.546; validation relative set size at α = 0.1 0.468 / 0.488 / 0.477 / 0.482 / 0.483. 1-layer Transformer, before epoch 100 / 200 / 300 / 400: training loss 0.957 / 0.827 / 0.809 / 0.786; validation loss 2.516 / 2.667 / 2.755 / 2.796; validation set size 0.491 / 0.470 / 0.477 / 0.474.

**Insight.** The Transformer has converged by the rule at 400 epochs. The per-step MLP has not at 500: with input dropout 0.5 its training loss keeps falling by about 2% per tenth of the run, slower than the geometric decay I extrapolated from the 200-epoch run (that extrapolation predicted about 0.7% and was wrong). The best checkpoint is unchanged (the first epochs are identical to the 200-epoch run), and the last-epoch test set size of the MLP is the same at 500 as at 200 epochs (0.464 against 0.466 at α = 0.1).

**Rules out.** More epochs at a constant learning rate of 1e-3 as the way to make the per-step MLP with input dropout 0.5 meet the 1% rule within 500 epochs; an effect of 200 against 500 epochs on the MLP's last-epoch set size.

**For the campaign's question.** The starting weights of the grid exist for both scorers, with a checkpoint every 50 epochs. Whether the MLP's last epoch counts as converged is [RESEARCHER]'s call: its held-out behaviour has stopped changing, its training loss has not.

## 2026-12-01: Rerun with input dropout 0.3 for the per-step MLP

[RESEARCHER], 2026-12-01: the per-step MLP's input dropout goes from 0.5 to 0.3, so that its training loss ends lower; the 1-layer Transformer (weight decay 0.5, input dropout 0.3) and the linear probe are unchanged. The outputs of the entry above were moved to `/export/home3/thanhdo/scratch/c005_superseded/mlp_indrop0.5_2026-12-01/cp_ce_converged/`.

```
Run:      cross-entropy baseline, per-step MLP 500 epochs, 1-layer Transformer 400, linear probe 200, weights every 50 epochs; per-step MLP with input dropout 0.3
Command:  PROCS_PER_GPU=1 bash scripts/experiments/c005_conformal_training_to_convergence/cp_ce_converged/script.sh
Needs:    3 H100 on node06, ~5 min
Writes:   assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/
Smoke:    passed on 2026-11-30 with the same code (only the dropout value changed)
Resume:   yes, skips finished runs
Decides:  None
```

Launched 2026-12-01 in Slurm job 1131023 (baseline, then learning curve; `/export/home3/thanhdo/scratch/c005_logs/c005_baseline2.sh`).

### Status (2026-12-01)

The baseline part of job 1131023 finished (`.ce.done`, `.report.done`, `.done`) before [RESEARCHER] stopped the job during the learning curve. Its results are on disk but have not been read or checked yet; no result is recorded here.

## 2026-12-01: Rerun to 500 epochs with weights every 50 epochs

[RESEARCHER], 2026-12-01: stop the grid; rerun the baseline with the per-step MLP and the 1-layer Transformer at 500 epochs, input dropout 0.3 for the MLP (Transformer already 0.3, weight decay 0.5), weights saved every 50 epochs. The per-step MLP (500 epochs) and the linear probe (200 epochs) are kept from job 1131023, which finished on 2026-12-01 with these settings; the Transformer had run 400 epochs there and is rerun at 500 (its 400-epoch outputs are in `/export/home3/thanhdo/scratch/c005_superseded/transformer_400ep_2026-12-01/`). The 200-epoch results of the entry above are in `/export/home3/thanhdo/scratch/c005_superseded/`.

```
Run:      cross-entropy baseline to 500 epochs: per-step MLP (input dropout 0.3) and 1-layer Transformer (weight decay 0.5, input dropout 0.3), linear probe 200 epochs; weights every 50 epochs
Command:  PROCS_PER_GPU=1 bash scripts/experiments/c005_conformal_training_to_convergence/cp_ce_converged/script.sh
Needs:    1 H100 on node06, ~10 min (Slurm job 1131024; only the Transformer trains, the other two are on disk)
Writes:   assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/
Smoke:    passed, 16 validation traces, 31 s, 1 H100 (before the epoch change; same code path)
Resume:   yes, skips finished runs
Decides:  None; shows whether the training loss meets the 1% rule at 500 epochs
```

### Result (2026-12-01, job 1131024, finished)

What was run: the card above; the Transformer trained 500 epochs in about 4 minutes on 1 H100. Artifacts checked: `.ce.done`, `.report.done`, `.done`; ten weight files `ep0050` to `ep0500` for the MLP and for the Transformer; `assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/results.md`, `results.json`, `plots/`.

Test relative set size, best (lowest validation classification loss) against last epoch, one seed:

| Scorer | Epochs | Best epoch | α = 0.05 best / last | α = 0.1 best / last | α = 0.2 best / last | Top-1 best / last | Training-loss change, last 10% of epochs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP, input dropout 0.3 | 500 | 10 | 0.562 / 0.664 | 0.426 / 0.537 | 0.275 / 0.370 | 0.400 / 0.364 | −0.0120 (2.29%), rule not met |
| 1-layer Transformer, weight decay 0.5, input dropout 0.3 | 500 | 7 | 0.533 / 0.651 | 0.419 / 0.512 | 0.255 / 0.305 | 0.407 / 0.387 | −0.0095 (1.24%), rule not met |
| linear probe | 200 | 9 | 0.622 / 0.628 | 0.479 / 0.487 | 0.284 / 0.308 | 0.365 / 0.337 | −0.0021 (0.12%), met from epoch 18 |

**Insight.** Neither the MLP nor the Transformer meets the 1% rule at 500 epochs: with input dropout the training loss keeps creeping down (about 0.01 per 50 epochs) and the relative change stays above 1% because the loss itself is small. The best epoch does not move (7 to 10). The last epoch gets worse with length: the Transformer's last-epoch set size at α = 0.1 is 0.512 at 500 epochs against 0.486 at 200, and the MLP with input dropout 0.3 ends at 0.537 against 0.466 with dropout 0.5 at 200 epochs.

**Rules out.** Reaching the 1% rule by training these two scorers longer at constant learning rate 1e-3 with input dropout, up to 500 epochs; expecting the best checkpoint to change with longer training.

**For the campaign's question.** "Last" is a memorising checkpoint whose distance from the best one grows with training length (0.09 to 0.11 at α = 0.1 at 500 epochs), so the start for the last-epoch grid must be fixed by [RESEARCHER]: which epoch (weights exist every 50 epochs) counts as converged.
