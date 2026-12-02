# Worklog: cp_old_loss_control

## 2026-11-29: full run

```
Run:      the C003 set-size loss on 1 − π at α = 0.05, 0.1, 0.2 with the learned threshold and the in-batch quantile, as the control for the new losses
Command:  sbatch -p RTXA6Kq --gres=gpu:1 -c 4 -J c004_old -o assets/experiments/c004_set_size_loss_revision/cp_old_loss_control/logs/slurm-%j.out --wrap "bash scripts/experiments/c004_set_size_loss_revision/cp_old_loss_control/script.sh"   (job 1130518)
Needs:    1 A6000, ~15 minutes
Writes:   assets/experiments/c004_set_size_loss_revision/cp_old_loss_control/{<arm>/sweep, <arm>/final, results.md, results.json, plots/}   (6 arms of 1 run each, plus 6 final runs)
Smoke:    passed, 6 runs of 2 epochs on the smoke inputs, under 1 minute, 1 card
Resume:   yes, skips finished training runs and finished stages
Decides:  None (control row of the campaign table)
```

Launched on [RESEARCHER]'s "build and run. go." (2026-11-29).

### Result

Job 1130518 finished: 6 sweep runs and 6 final runs, evaluation and 8 figures written. Files: `assets/experiments/c004_set_size_loss_revision/cp_old_loss_control/results.md`, `results.json`, `plots/summary.png`, `plots/run_<arm>.png`.

Test split, one seed, each arm at the α it was trained at. Cross-entropy is the C003 three-seed mean.

| α | Arm | Coverage | Relative set size | Difference to cross-entropy | Top-1 | Top-5 | Soft size, old loss | Soft size, log-probability |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.05 | cross-entropy | 0.943 | 0.586 | | 0.381 | 0.766 | | 0.578 |
| 0.05 | old loss, learned threshold | 0.951 | 0.616 | +0.030 | 0.389 | 0.750 | 0.608 | 0.609 |
| 0.05 | old loss, in-batch quantile | 0.940 | 0.578 | −0.007 | 0.379 | 0.754 | 0.598 | 0.566 |
| 0.1 | cross-entropy | 0.900 | 0.452 | | 0.381 | 0.766 | | 0.456 |
| 0.1 | old loss, learned threshold | 0.895 | 0.471 | +0.019 | 0.398 | 0.765 | 0.578 | 0.473 |
| 0.1 | old loss, in-batch quantile | 0.891 | 0.463 | +0.011 | 0.366 | 0.767 | 0.566 | 0.465 |
| 0.2 | cross-entropy | 0.808 | 0.307 | | 0.381 | 0.766 | | 0.323 |
| 0.2 | old loss, learned threshold | 0.788 | 0.298 | −0.008 | 0.384 | 0.761 | 0.489 | 0.320 |
| 0.2 | old loss, in-batch quantile | 0.792 | 0.311 | +0.005 | 0.369 | 0.762 | 0.474 | 0.324 |

**Insight.** The old loss gives no gain at α = 0.05 or 0.2 either: every arm is within 0.03 of cross-entropy, and the two arms that look smaller (−0.007, −0.008) also cover less than the reference (0.940 against 0.943, 0.788 against 0.808). At α = 0.1 it reproduces C003 (0.471 and 0.463 here, 0.469 and 0.464 there), so the campaign's code and batch size match the C003 runs. The old soft size is far from the real one at α = 0.1 and 0.2 (0.57 against 0.47, 0.48 against 0.30) and close only at α = 0.05, where the real size happens to sit near 0.6.

**Rules out.** Training at α = 0.05 or 0.2 as a way to make the C003 loss work; a change of code or batch size as a source of difference between C003 and C004 numbers.

**For the campaign's question.** The control row is in place: the new losses are compared with cross-entropy and with this loss at the same α.
