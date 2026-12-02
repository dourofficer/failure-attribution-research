# Worklog: cp_size_weight_grid_300ep

## 2026-12-01, launch

```
Run:      The set-size grid from the best cross-entropy epoch, rerun with a set-size stage of 300 epochs instead of 150, to see whether longer training changes the comparison with cross-entropy (asked by [RESEARCHER])
Command:  START=best bash scripts/experiments/c006_conformal_training_prm800k/cp_size_weight_grid_300ep/script.sh
Needs:    4 H100 on node06 (5 processes per card under CUDA MPS), ~5 hours; Slurm job 1131134
Writes:   assets/experiments/c006_conformal_training_prm800k/cp_size_weight_grid_300ep/from_best/
Smoke:    passed, 36 runs of 12 epochs on the 70-trace smoke cache, 1 minute, CPU
Resume:   yes, skips finished runs
Decides:  None (no kill bar in C006); read against the 150-epoch grid and the cross-entropy baseline at its best epoch
```

**What is run.** The code, grid, selection rule and report of `cp_size_weight_grid`, copied; the only changes are 300 epochs and the step decay after epochs 150 and 225 (still 50% and 75% of the stage). 2 scorers (per-step MLP, 1-layer Transformer) x 3 set-size losses x 2 threshold methods (learned threshold, in-batch quantile) x 3 alphas x 8 weights = 288 fine-tunes, plus 6 controls that continue with cross-entropy alone for the same 300 epochs. Start: the epoch of lowest validation cross-entropy of `cp_ce_converged`.

## 2026-12-01, stopped

**What happened.** [RESEARCHER] asked to stop training about 15 minutes after the launch; Slurm job 1131134 was cancelled. 3 of 294 runs had finished (all per-step MLP), no report was made, and `assets/experiments/c006_conformal_training_prm800k/cp_size_weight_grid_300ep/from_best/` holds those three runs and the logs. Speed while it ran: about 3.4 s per epoch for a fine-tune with 20 processes on 4 H100, which puts the full grid at about 4 hours.

**Result.** None. **Rules out:** nothing. **Meaning for the question:** none; whether a 300-epoch set-size stage changes the comparison is still untested. The run is resumable: the same command skips the three finished runs.
