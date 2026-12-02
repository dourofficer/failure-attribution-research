# Worklog: cp_trace_budget_penalty

## 2026-11-29: full run

```
Run:      conformal training with a per-trace budget penalty (target reductions 60, 70, 80%), learned threshold and in-batch quantile, at α = 0.05, 0.1, 0.2
Command:  sbatch -p RTXA6Kq --gres=gpu:4 -c 16 -J c004_budget -o assets/experiments/c004_set_size_loss_revision/cp_trace_budget_penalty/logs/slurm-%j.out --wrap "bash scripts/experiments/c004_set_size_loss_revision/cp_trace_budget_penalty/script.sh"   (job 1130530)
Needs:    4 A6000, ~20 minutes
Writes:   assets/experiments/c004_set_size_loss_revision/cp_trace_budget_penalty/{<arm>/sweep, <arm>/final, results.md, results.json, plots/}   (18 arms × 3 weights, plus 18 final runs)
Smoke:    passed, 18 sweep runs and 18 final runs of 2 epochs on the smoke inputs, about 1 minute, 1 card
Resume:   yes, skips finished training runs and finished stages
Decides:  test relative set size of each arm against cross-entropy at the same α (0.586, 0.452, 0.307); the campaign's bar is a gain of 0.02
```

Launched on [RESEARCHER]'s "build and run. go." (2026-11-29). τ is inherited from `assets/experiments/c004_set_size_loss_revision/cp_logprob_size_loss/<arm>/best.json`.

### Result

Job 1130530 finished: 54 sweep runs and 18 final runs, evaluation and figures written. Files: `assets/experiments/c004_set_size_loss_revision/cp_trace_budget_penalty/results.md`, `results.json`, `plots/summary.png`, `plots/sweep.png`, `plots/run_<arm>.png`. Inherited τ: learned threshold 1, 1, 0.25 and in-batch quantile 0.25, 1, 0.25 at α = 0.05, 0.1, 0.2.

Test relative set size, one seed, each arm at the α it was trained at (difference to cross-entropy in brackets; coverage after the slash):

| α | Cross-entropy | Threshold | Target 60% | Target 70% | Target 80% |
| --- | --- | --- | --- | --- | --- |
| 0.05 | 0.586 / 0.943 | learned | 0.637 (+0.052) / 0.957 | 0.636 (+0.050) / 0.956 | 0.635 (+0.049) / 0.955 |
| 0.05 | | in-batch quantile | 0.593 (+0.007) / 0.949 | 0.592 (+0.006) / 0.948 | 0.600 (+0.015) / 0.951 |
| 0.1 | 0.452 / 0.900 | learned | 0.480 (+0.028) / 0.896 | 0.468 (+0.016) / 0.892 | 0.477 (+0.025) / 0.896 |
| 0.1 | | in-batch quantile | 0.443 (−0.009) / 0.893 | 0.457 (+0.005) / 0.891 | 0.448 (−0.004) / 0.895 |
| 0.2 | 0.307 / 0.808 | learned | 0.293 (−0.014) / 0.791 | 0.307 (+0.000) / 0.800 | 0.304 (−0.003) / 0.796 |
| 0.2 | | in-batch quantile | 0.306 (−0.000) / 0.814 | 0.303 (−0.004) / 0.803 | 0.305 (−0.001) / 0.801 |

Top-1 is 0.368 to 0.389 and top-5 0.750 to 0.769 across the 18 arms, against 0.381 and 0.766 for cross-entropy.

**Insight.** A per-trace budget does not shrink the calibrated sets. No arm reaches the 0.02 bar; the best, the 60% budget with the learned threshold at α = 0.2 (−0.014), covers 0.791 against the reference's 0.808. The target makes almost no difference: the three targets are within 0.002 of each other at α = 0.05 with the learned threshold, and within 0.014 elsewhere. As expected, budgets tighter than what the ranking supports are not met after calibration: at α = 0.1 the sets keep 44 to 48% of the steps under budgets of 40, 30 and 20%. The penalty did not cost accuracy either: top-1 and top-5 stay within 0.016 of cross-entropy. With the learned threshold at α = 0.05 the sets are 0.05 larger than cross-entropy.

**Rules out.** An explicit per-trace cap on the soft count, at target reductions of 60 to 80%, as a way to get smaller calibrated sets from this scorer and these features; the fear that an infeasible budget would wreck top-1 accuracy at these weights.

**For the campaign's question.** 18 more arms, none at the bar.
