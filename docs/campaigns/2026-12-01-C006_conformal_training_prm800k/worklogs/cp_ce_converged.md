# Worklog: cp_ce_converged

## 2026-12-01: launch (job 1131056)

```
Run:      Cross-entropy baseline with the chosen recipe (peak lr 1e-4, step decay after epochs 250 and 375, weight decay 0.1, input dropout 0.3, 500 epochs) for the per-step MLP, the 1-layer Transformer and the linear probe; best and last epoch on test
Command:  PROCS_PER_GPU=3 bash scripts/experiments/c006_conformal_training_prm800k/cp_ce_converged/script.sh   (Slurm job 1131056: sbatch -p PH100q -w node06 --gres=gpu:1 -c 12 --mem=64G -t 02:00:00)
Needs:    1 H100 on node06, ~0.5 h
Writes:   assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/
Smoke:    passed, 3 runs of 12 epochs on 70 traces, under 1 minute, CPU
Resume:   yes, skips finished runs
Decides:  None; gives the baseline test relative set size at α = 0.05, 0.1, 0.2 and the starting checkpoints of the set-size grid
```

## 2026-12-01: result (job 1131056, completed in 14 minutes)

**What was run.** Three runs of 500 epochs with the chosen recipe, then the report. Verified: three run files, the last-epoch and lowest-validation-loss weights of every scorer, `results.json`, `results.md`, 4 figures.

**Result.** `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/results.md`. Test relative set size at α = 0.05 / 0.1 / 0.2, one seed, calibrated on the calibration split:

| Scorer | Best epoch (lowest validation loss) | Last epoch (500) | Top-1 best / last |
| --- | --- | --- | --- |
| per-step MLP | 0.537 / 0.394 / 0.250 (epoch 14) | 0.633 / 0.482 / 0.317 | 0.439 / 0.375 |
| 1-layer Transformer | 0.523 / 0.381 / 0.245 (epoch 17) | 0.597 / 0.451 / 0.295 | 0.439 / 0.397 |
| linear probe | 0.557 / 0.429 / 0.273 (epoch 88) | 0.558 / 0.429 / 0.276 | 0.419 / 0.417 |

All three meet the 1% rule (training loss change over the last 10% of epochs: 0.48%, 0.24%, 0.02%). Test coverage is within its 95% interval over problems of the target for every scorer, checkpoint and α except the linear probe at α = 0.1, which covers 0.907 (interval 0.899 to 0.916). The soft set size on log-probabilities at temperature 0.5 tracks the real test size within 0.02 (for example 0.405 against 0.394); the two losses on probabilities do not (0.547 and 0.509 against 0.394, and they stay at 0.51 to 0.57 when the real size goes to 0.48).

**Insight.** The MLP and the Transformer end at the same top-1 at their best epoch (0.439) and the Transformer's sets are 0.005 to 0.014 smaller. The linear probe does not overfit (best and last are equal) and sits 0.02 to 0.05 above the MLP at its best epoch, but below the MLP's last epoch: a converged MLP is worse than a linear probe. The numbers reproduce the recipe-grid runs of the same recipe exactly.

**Rules out.** The linear probe as an equal of the small scorers at their best epoch on this data; the two probability-based soft sizes as trackers of the real set size (as in C003 to C005).

**Meaning for the question.** These are the cross-entropy references for the set-size grid: any set-size fine-tune has to beat its 150-epoch cross-entropy control, and for context 0.394 (MLP) and 0.381 (Transformer) at α = 0.1 at the best epoch.
