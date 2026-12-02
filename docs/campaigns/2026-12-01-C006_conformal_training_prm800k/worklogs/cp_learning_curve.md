# Worklog: cp_learning_curve

## 2026-12-01: launch (job 1131057)

```
Run:      The cross-entropy baseline on nested subsets of 10, 20, 40 and 80% of the 5,042 training problems, three scorers, chosen recipe; the 100% point is read from the baseline
Command:  PROCS_PER_GPU=3 bash scripts/experiments/c006_conformal_training_prm800k/cp_learning_curve/script.sh   (Slurm job 1131057: sbatch -p PH100q -w node06 --gres=gpu:2 -c 16 --mem=96G -t 03:00:00)
Needs:    2 H100 on node06, ~0.5 h
Writes:   assets/experiments/c006_conformal_training_prm800k/cp_learning_curve/
Smoke:    passed, 9 runs of 12 epochs on 6 training problems, under 1 minute, CPU
Resume:   yes, skips finished runs
Decides:  None; shows whether test set size still falls with more training problems
```

## 2026-12-01: result (job 1131057, completed in 16 minutes)

**What was run.** 12 runs of 500 epochs (3 scorers × 10, 20, 40, 80% of the training problems), then the report with the 100% point read from the baseline. Verified: 12 run files, `results.json`, `results.md`, 3 figures.

**Result.** `assets/experiments/c006_conformal_training_prm800k/cp_learning_curve/results.md`. Test relative set size at α = 0.1 at the best epoch (last epoch in brackets), by share of the 5,042 training problems:

| Scorer | 10% (504 problems, 2,647 traces) | 20% (1,008, 5,257) | 40% (2,017, 10,532) | 80% (4,034, 20,792) | 100% (5,042, 26,152) |
| --- | --- | --- | --- | --- | --- |
| per-step MLP | 0.463 (0.568) | 0.446 (0.571) | 0.411 (0.542) | 0.395 (0.487) | 0.394 (0.482) |
| 1-layer Transformer | 0.457 (0.631) | 0.433 (0.573) | 0.413 (0.509) | 0.389 (0.478) | 0.381 (0.451) |
| linear probe | 0.475 (0.481) | 0.456 (0.455) | 0.436 (0.435) | 0.430 (0.430) | 0.429 (0.429) |

Top-1 at the best epoch rises from 0.38 to 0.40 at 10% to 0.42 to 0.44 at 100%. The same pattern holds at α = 0.05 and 0.2.

**Insight.** Each doubling of the training problems buys about 0.02 to 0.03 of set size up to 40%, then the gain shrinks: from 80% to 100% it is 0.001 (MLP), 0.008 (Transformer) and 0.001 (linear probe). The gap between best and last epoch narrows with more data (MLP 0.105 at 10%, 0.088 at 100%; Transformer 0.174 to 0.070) but does not close.

**Rules out.** More PRM800K training problems of the same kind as a route to much smaller sets with these scorers: the curve is nearly flat at the top for the MLP and the linear probe. Further subsampling as harmless below about 80% of the problems.

**Meaning for the question.** The baseline is close to what this data gives these scorers, so a gain from a set-size loss would not be explained by data starvation of the baseline. Keeping all traces ([RESEARCHER], 2026-12-01) was right for the Transformer and neutral for the MLP.
