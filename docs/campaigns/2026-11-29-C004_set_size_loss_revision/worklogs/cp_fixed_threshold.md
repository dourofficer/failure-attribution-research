# Worklog: cp_fixed_threshold

## 2026-11-29: full run

```
Run:      the set-size loss on log-probabilities with a constant threshold (0.7, 0.8, 0.9 and the cross-entropy baseline's calibrated threshold), selected and evaluated at α = 0.05, 0.1, 0.2
Command:  sbatch -p RTXA6Kq --gres=gpu:1 -c 4 -J c004_fixed -o assets/experiments/c004_set_size_loss_revision/cp_fixed_threshold/logs/slurm-%j.out --wrap "bash scripts/experiments/c004_set_size_loss_revision/cp_fixed_threshold/script.sh"   (job 1130531)
Needs:    1 A6000, ~20 minutes
Writes:   assets/experiments/c004_set_size_loss_revision/cp_fixed_threshold/{<arm>/sweep, <arm>/final, results.md, results.json, plots/}   (12 arms × 3 weights, plus 12 final runs)
Smoke:    passed, 12 sweep runs and 12 final runs of 2 epochs on the smoke inputs, about 1 minute, 1 card
Resume:   yes, skips finished training runs and finished stages
Decides:  test relative set size of each arm against cross-entropy at the same α (0.586, 0.452, 0.307); the campaign's bar is a gain of 0.02
```

Launched on [RESEARCHER]'s "build and run. go." (2026-11-29). τ is inherited from `assets/experiments/c004_set_size_loss_revision/cp_logprob_size_loss/<arm>/best.json`.

### Result

Job 1130531 finished: 36 sweep runs and 12 final runs, evaluation and figures written. Files: `assets/experiments/c004_set_size_loss_revision/cp_fixed_threshold/results.md`, `results.json`, `plots/summary.png`, `plots/sweep.png`, `plots/run_<arm>.png`. Inherited τ: 1, 1 and 0.25 at α = 0.05, 0.1 and 0.2.

Test relative set size, one seed, selected and evaluated at each α (difference to cross-entropy in brackets; coverage after the slash):

| α | Cross-entropy | Threshold 0.7 | Threshold 0.8 | Threshold 0.9 | Baseline's calibrated threshold (0.991, 0.982, 0.961) |
| --- | --- | --- | --- | --- | --- |
| 0.05 | 0.586 / 0.943 | 0.615 (+0.030) / 0.950 | 0.609 (+0.023) / 0.949 | 0.616 (+0.030) / 0.951 | 0.619 (+0.034) / 0.958 |
| 0.1 | 0.452 / 0.900 | 0.470 (+0.018) / 0.894 | 0.474 (+0.022) / 0.896 | 0.471 (+0.018) / 0.892 | 0.469 (+0.017) / 0.890 |
| 0.2 | 0.307 / 0.808 | 0.311 (+0.005) / 0.804 | 0.308 (+0.002) / 0.794 | 0.316 (+0.010) / 0.797 | 0.302 (−0.005) / 0.787 |

Top-1 is 0.373 to 0.395 and top-5 0.745 to 0.767, against 0.381 and 0.766 for cross-entropy.

**Insight.** Where the threshold sits during training does not matter. Thresholds from 0.7 to 0.99 give the same sets within 0.014 at every α, and the same as the learned threshold of `cp_logprob_size_loss` (0.614, 0.472, 0.314). So tracking the quantile adds nothing over a constant, and the set-size term as a whole changes the calibrated sets by no more than the seed spread, with a slight loss at α = 0.05. The low thresholds did not turn into a confidence penalty that hurts top-1 (0.387 to 0.395 at 0.7 and α ≤ 0.1), and did not sharpen the model into smaller sets either.

**Rules out.** The choice of training threshold (constant at 0.7 to 0.99, or learned) as a lever on calibrated set size; a fixed threshold as a cheaper route to what conformal training was meant to give.

**For the campaign's question.** 12 more arms, none at the bar. With all five experiments in, 42 trained arms are within −0.014 to +0.052 of cross-entropy and none gains 0.02: the kill bar is reached.
