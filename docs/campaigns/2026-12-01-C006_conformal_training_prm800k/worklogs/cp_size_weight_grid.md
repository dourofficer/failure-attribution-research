# Worklog: cp_size_weight_grid

## 2026-12-01: launch (job 1131058, starts when jobs 1131056 and 1131057 end successfully)

```
Run:      Fine-tune the converged cross-entropy MLP and Transformer for 150 epochs with cross-entropy plus a set-size loss (3 losses × 2 threshold methods × 3 α × 8 weights = 288 runs, plus 6 cross-entropy controls), first from the last epoch, then from the lowest-validation-loss epoch
Command:  START=last PROCS_PER_GPU=4 bash scripts/experiments/c006_conformal_training_prm800k/cp_size_weight_grid/script.sh, then the same with START=best   (Slurm job 1131058: sbatch -p PH100q -w node06 --gres=gpu:4 -c 32 --mem=200G -t 10:00:00 --dependency=afterok:1131056:1131057)
Needs:    4 H100 on node06, ~2.5 to 4 h for both starts
Writes:   assets/experiments/c006_conformal_training_prm800k/cp_size_weight_grid/from_last/ and from_best/ (about 6 GB)
Smoke:    passed, 36 runs of 12 epochs per start on 70 traces, about 1 minute per start, CPU
Resume:   yes, skips finished runs
Decides:  whether any set-size fine-tune gives a smaller test relative set size than the cross-entropy control at the same α (paired interval over problems); no kill bar
```

Fine-tune optimiser: the chosen cross-entropy recipe restarted (peak lr 1e-4 with 2 warm-up epochs, ×0.1 after epochs 75 and 112, weight decay 0.1, input dropout 0.3), the same for fine-tunes and controls. Learned threshold uses the half-batch layout of the DPSM reference code (`mode: dpsm_half`), as built in C005.

## 2026-12-01: result, start from the last epoch (job 1131058, first half, 2 h 35 min of training)

**What was run.** 294 runs of 150 epochs from the last epoch (500) of the cross-entropy MLP and Transformer: 288 fine-tunes and 6 cross-entropy controls. Verified: 294 run files, `results.json`, `results.md`, 9 figures in `from_last/plots/`.

**Result.** `assets/experiments/c006_conformal_training_prm800k/cp_size_weight_grid/from_last/results.md`. Test relative set size, one seed; differences are against the cross-entropy control continued for the same 150 epochs, with paired 95% intervals over the 1,000 test problems. Per loss and threshold method the weight is selected on validation.

| α | Scorer | Baseline best / last epoch | Control, last epoch | Best in-batch-quantile fine-tune, last epoch (loss, weight) | Difference to control [95% interval] | Best learned-threshold fine-tune, last epoch: difference to control |
| --- | --- | --- | --- | --- | --- | --- |
| 0.05 | MLP | 0.537 / 0.633 | 0.638 | 0.586 (log-probability τ 0.5, weight 2) | −0.052 [−0.056, −0.048] | −0.011 [−0.013, −0.008] |
| 0.05 | Transformer | 0.523 / 0.597 | 0.604 | 0.581 (probability τ 0.1, weight 2) | −0.022 [−0.026, −0.019] | +0.003 [+0.001, +0.005] |
| 0.1 | MLP | 0.394 / 0.482 | 0.484 | 0.438 (probability τ 0.1, weight 2) | −0.047 [−0.051, −0.042] | +0.002 [+0.001, +0.004] |
| 0.1 | Transformer | 0.381 / 0.451 | 0.452 | 0.443 (log-probability τ 0.5, weight 2) | −0.009 [−0.011, −0.006] | −0.000 [−0.002, +0.002] |
| 0.2 | MLP | 0.250 / 0.317 | 0.316 | 0.281 (probability τ 0.1, weight 2) | −0.035 [−0.039, −0.031] | +0.004 [+0.002, +0.005] |
| 0.2 | Transformer | 0.245 / 0.295 | 0.301 | 0.283 (probability τ 0.1, weight 2) | −0.018 [−0.020, −0.015] | +0.003 [+0.001, +0.004] |

At the selected epoch (lowest validation soft set size) the in-batch-quantile fine-tunes are 0.016 to 0.053 below their like-for-like control for the MLP and 0.005 to 0.018 for the Transformer. Test coverage stays on target in every row (all intervals contain 1 − α, except the MLP log-probability in-batch arm at α = 0.05, selected epoch, 0.956 [0.950, 0.962], and its α = 0.2 counterpart at 0.792 [0.780, 0.804], both touching the target at the interval's edge). The control itself does not move: it stays within 0.007 of the baseline's last epoch.

**Insight.** Starting from the converged (overfit) cross-entropy model, the set-size loss with the in-batch quantile (the ConfTr form) gives clearly smaller sets than continuing with cross-entropy: up to 0.05 for the MLP and 0.02 for the Transformer, with intervals far from zero. The learned threshold (the DPSM form) gives nothing (−0.011 to +0.004). The selected weight is the largest of the grid (2) in most in-batch arms, so the gain may not have peaked. But no fine-tune from this start reaches the baseline's best epoch: the best are 0.586 against 0.537 (α = 0.05), 0.438 against 0.394 (α = 0.1) and 0.281 against 0.250 (α = 0.2) for the MLP. The gain repairs part of the overfitting; early stopping repairs more.

**Rules out.** The learned-threshold form as a source of gain from an overfit start, at any of 8 weights and 3 losses; "set-size losses do nothing on frozen features" in its general form (the in-batch form moves the sets by 0.02 to 0.05 against its control).

**Meaning for the question.** Against the control the campaign's question gets a yes for the in-batch quantile from the last epoch. Whether that is a real set-size gain or only a regulariser against memorisation is decided by the second start (from the lowest-validation-loss epoch), where the cross-entropy model is not overfit.

## 2026-12-02: result, start from the lowest-validation-loss epoch (job 1131058, second half; whole job completed in 5 h 24 min)

**What was run.** The same 294 runs of 150 epochs, started from the lowest-validation-loss epoch of the cross-entropy MLP (epoch 14) and Transformer (epoch 17). Verified: 294 run files, `results.json`, `results.md`, 9 figures in `from_best/plots/`; both starts together use 6.4 GB.

**Result.** `assets/experiments/c006_conformal_training_prm800k/cp_size_weight_grid/from_best/results.md`. Test relative set size, one seed; intervals are paired 95% intervals over the 1,000 test problems.

At the selected epoch (lowest validation soft set size), the best fine-tune against the baseline's best epoch:

| α | Scorer | Baseline, best epoch | Control, best epoch | Best fine-tune, selected epoch (loss, threshold, weight) | Difference to control [95% interval] |
| --- | --- | --- | --- | --- | --- |
| 0.05 | MLP | 0.537 | 0.530 | 0.530 (probability τ 0.1, learned threshold, 0.1) | −0.001 [−0.003, +0.002] |
| 0.05 | Transformer | 0.523 | 0.520 | 0.515 (log-probability τ 0.5, learned threshold, 1) | −0.005 [−0.008, −0.002] |
| 0.1 | MLP | 0.394 | 0.390 | 0.390 (probability τ 1, learned threshold, 2) | +0.000 [−0.001, +0.001] |
| 0.1 | Transformer | 0.381 | 0.380 | 0.374 (log-probability τ 0.5, learned threshold, 1.5) | −0.006 [−0.009, −0.003] |
| 0.2 | MLP | 0.250 | 0.248 | 0.246 (log-probability τ 0.5, in-batch quantile, 1.5) | −0.002 [−0.004, −0.000] |
| 0.2 | Transformer | 0.245 | 0.246 | 0.241 (log-probability τ 0.5, in-batch quantile, 0.1) | −0.004 [−0.006, −0.002] |

At the last epoch (150 epochs after the start), the log-probability loss with the in-batch quantile against the control:

| α | Scorer | Control, last epoch | Fine-tune, last epoch (weight) | Difference to control [95% interval] | Baseline, best epoch |
| --- | --- | --- | --- | --- | --- |
| 0.05 | MLP | 0.568 | 0.544 (0.75) | −0.024 [−0.029, −0.019] | 0.537 |
| 0.05 | Transformer | 0.586 | 0.514 (2) | −0.071 [−0.076, −0.066] | 0.523 |
| 0.1 | MLP | 0.423 | 0.390 (1.5) | −0.033 [−0.037, −0.028] | 0.394 |
| 0.1 | Transformer | 0.426 | 0.377 (1.5) | −0.049 [−0.053, −0.045] | 0.381 |
| 0.2 | MLP | 0.271 | 0.247 (1.5) | −0.024 [−0.027, −0.021] | 0.250 |
| 0.2 | Transformer | 0.273 | 0.246 (1.5) | −0.027 [−0.030, −0.024] | 0.245 |

The learned threshold at the last epoch is within −0.019 to +0.017 of the control. Test coverage is on target throughout (intervals contain 1 − α, the lowest being 0.793 [0.781, 0.805] at α = 0.2).

**Insight.** From a model that is not overfit, no set-size loss gives meaningfully smaller sets than cross-entropy at its best epoch: the largest gain is 0.006 against the control and 0.009 against the baseline (Transformer, 0.514 against 0.523 at α = 0.05), on one seed and after choosing among 6 arms and 8 weights. What the in-batch-quantile loss does is stop the degradation: 150 epochs later the cross-entropy control has grown its sets by 0.02 to 0.07 while the fine-tune still sits at the early-stopped level. Together with the first start (a gain of 0.02 to 0.05 that did not reach the early-stopped level), the set-size loss with the in-batch quantile acts as a regulariser against memorisation, not as a way below the cross-entropy optimum. The learned threshold does not have this effect.

**Rules out.** A set-size gain of 0.01 or more over early-stopped cross-entropy for width-64 scorers on frozen layer-24 activations of PRM800K, for 3 soft-size losses, 2 threshold methods, 8 weights from 0.1 to 2 and 3 values of α, from either start; the learned threshold (DPSM form, half-batch layout) as useful in this setting at all; weights up to 2 as too small to matter (the in-batch arms move the sets by up to 0.07 against their control).

**Meaning for the question.** The campaign's question (does cross-entropy plus a set-size loss give smaller calibrated sets than cross-entropy alone, trained to convergence) gets two answers. Compared at equal training length, yes for the in-batch quantile: 0.02 to 0.07 smaller sets than converged cross-entropy. Compared with cross-entropy stopped at its lowest validation loss, no: the difference is at most 0.009. The practical gain of conformal training here is robustness to training length, which early stopping already provides. All experiments of C006 are done.
