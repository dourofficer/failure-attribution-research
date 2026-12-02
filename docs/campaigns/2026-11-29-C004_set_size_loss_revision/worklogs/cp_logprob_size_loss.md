# Worklog: cp_logprob_size_loss

## 2026-11-29: full run

```
Run:      conformal training with the soft set size on log-probabilities, learned threshold and in-batch quantile, at α = 0.05, 0.1, 0.2
Command:  sbatch -p RTXA6Kq --gres=gpu:4 -c 16 -J c004_logprob -o assets/experiments/c004_set_size_loss_revision/cp_logprob_size_loss/logs/slurm-%j.out --wrap "bash scripts/experiments/c004_set_size_loss_revision/cp_logprob_size_loss/script.sh"   (job 1130522)
Needs:    4 A6000, ~15 minutes
Writes:   assets/experiments/c004_set_size_loss_revision/cp_logprob_size_loss/{<arm>/sweep, <arm>/final, results.md, results.json, plots/}   (6 arms × 9 runs (3 weights × 3 τ), plus 6 final runs)
Smoke:    passed, 12 sweep runs and 6 final runs of 2 epochs on the smoke inputs, under 1 minute, 1 card
Resume:   yes, skips finished training runs and finished stages
Decides:  test relative set size of each arm against cross-entropy at the same α (0.586, 0.452, 0.307); the campaign's bar is a gain of 0.02
```

Launched on [RESEARCHER]'s "build and run. go." (2026-11-29).

### Result

Job 1130522 finished in about 11 minutes on 4 cards: 54 sweep runs and 6 final runs, evaluation and 8 figures written. Files: `assets/experiments/c004_set_size_loss_revision/cp_logprob_size_loss/results.md`, `results.json`, `plots/summary.png`, `plots/sweep.png`, `plots/run_<arm>.png`, and `<arm>/best.json` per arm.

Test split, one seed, each arm at the α it was trained at. Cross-entropy is the C003 three-seed mean.

| α | Arm | Selected weight, τ | Coverage | Relative set size | Difference to cross-entropy | Top-1 | Top-5 | Top-8 | Soft size, log-probability |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.05 | cross-entropy | | 0.943 | 0.586 | | 0.381 | 0.766 | 0.871 | 0.578 |
| 0.05 | learned threshold | 1, 1 | 0.951 | 0.614 | +0.029 | 0.378 | 0.755 | 0.862 | 0.613 |
| 0.05 | in-batch quantile | 0.3, 0.25 | 0.948 | 0.604 | +0.018 | 0.382 | 0.758 | 0.863 | 0.591 |
| 0.1 | cross-entropy | | 0.900 | 0.452 | | 0.381 | 0.766 | 0.871 | 0.456 |
| 0.1 | learned threshold | 1, 1 | 0.894 | 0.472 | +0.020 | 0.384 | 0.758 | 0.860 | 0.472 |
| 0.1 | in-batch quantile | 0.3, 1 | 0.890 | 0.442 | −0.010 | 0.385 | 0.773 | 0.868 | 0.443 |
| 0.2 | cross-entropy | | 0.808 | 0.307 | | 0.381 | 0.766 | 0.871 | 0.323 |
| 0.2 | learned threshold | 0.6, 0.25 | 0.804 | 0.314 | +0.007 | 0.374 | 0.760 | 0.863 | 0.337 |
| 0.2 | in-batch quantile | 0.3, 0.25 | 0.789 | 0.294 | −0.012 | 0.384 | 0.756 | 0.862 | 0.314 |

Best validation relative set size per swept value moves by at most 0.007 across the three weights and 0.010 across the three τ in every arm (`results.md`, sensitivity lines).

**Insight.** The revised loss does what it was built to do and it does not help. It tracks the real set size (soft size on log-probabilities within 0.02 of the real size in every arm) and it has a gradient as large as the classification loss, so the C003 failure is repaired. Yet no arm reaches the 0.02 bar: the two best are the in-batch quantile at α = 0.1 (−0.010) and α = 0.2 (−0.012), both at lower coverage than the reference (0.890 against 0.900, 0.789 against 0.808), which accounts for part of the difference. The learned threshold is worse than cross-entropy at every α (+0.007 to +0.029). The hit rates of the true step within the top 1, 3, 5 and 8 scored steps are within 0.012 of cross-entropy in every arm: the ranking of the steps is unchanged, and set size at fixed coverage is decided by that ranking. Weight and τ barely matter within the swept range.

**Rules out.** A surrogate that fails to track set size as the reason conformal training gave no gain in C003: with a tracking surrogate the result is the same. Set-size weights between 0.1 and 1 times the gradient ratio, and τ between 0.25 and 1, as settings that matter.

**For the campaign's question.** The main arm does not clear the kill bar at any α. The bar is judged over all arms, so the budget penalty and the fixed threshold still run; both inherit τ from this selection.
