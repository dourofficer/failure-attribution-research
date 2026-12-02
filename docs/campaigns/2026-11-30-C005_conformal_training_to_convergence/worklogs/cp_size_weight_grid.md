# Worklog: `cp_size_weight_grid`

## 2026-11-30, run 1: start from the last-epoch checkpoint (inside holder allocation, Slurm job 1130964)

```
Run:      Fine-tune the converged cross-entropy model (epoch 200) for 150 epochs with cross-entropy plus a set-size loss, to see whether any loss, threshold method or weight gives smaller calibrated sets than cross-entropy continued: 2 scorers × 3 losses × learned threshold (DPSM) and in-batch quantile (ConfTr) × 3 α × 8 weights = 288 runs, plus 6 cross-entropy controls
Command:  START=last GPUS="0 1 2" PROCS_PER_GPU=3 bash scripts/experiments/c005_conformal_training_to_convergence/cp_size_weight_grid/script.sh
Needs:    3 A100 on node02, ~3.5 hours
Writes:   assets/experiments/c005_conformal_training_to_convergence/cp_size_weight_grid/from_last/
Smoke:    passed, 96 traces, 36 runs of 12 epochs, under 1 minute, 1 card (both starts)
Resume:   yes, skips finished runs
Decides:  None (no kill bar)
```

Launched under `Launch: auto` ([RESEARCHER], 2026-11-30), last-epoch start first as ordered; the best-validation start (`START=best`, into `from_best/`) follows when this one is done.

**Stopped by [RESEARCHER]** (2026-11-30) after about 20 minutes, with about 30 of 294 runs finished and no report: the best checkpoint is to be selected by validation top-1 accuracy instead of validation set size, and the experiment rerun. No result. The partial outputs were moved out of the repo to `/export/home3/thanhdo/scratch/c005_superseded/grid_from_last_stopped_2026-11-30/`. Rules out: nothing.

## 2026-11-30: Relaunch from both starts with the settings decided on 2026-11-30

Changes since the stopped run: fine-tunes and controls carry the scorer's regularisation; a fine-tune's selected epoch is the one with the lowest soft set-size loss on validation (its own loss, threshold calibrated on validation at its α, two-fold); a control's selected epoch is the one with the lowest validation classification loss, with like-for-like rows at the epoch of lowest validation soft size for each loss; the best start reads the baseline's lowest-validation-loss weights.

```
Run:      294 runs per start (288 fine-tunes: 2 scorers × 3 losses × learned threshold and in-batch quantile × 3 α × 8 weights; 6 cross-entropy controls), 150 epochs, first from the last-epoch baseline weights, then from the best ones
Command:  START=last PROCS_PER_GPU=4 bash scripts/experiments/c005_conformal_training_to_convergence/cp_size_weight_grid/script.sh, then the same with START=best
Needs:    4 H100 on node06, ~1.5 to 2 h per start (not measured on H100)
Writes:   assets/experiments/c005_conformal_training_to_convergence/cp_size_weight_grid/from_last/ and from_best/
Smoke:    passed for both starts, 34 s and 32 s, 1 H100
Resume:   yes, skips finished runs
Decides:  None (no kill bar); the table of test relative set size of every fine-tune against its control
```

Launched 2026-11-30 as part of Slurm job 1131011 (`sbatch -p PH100q -w node06 --gres=gpu:4 -c 32 --mem=64G -t 12:00:00 /export/home3/thanhdo/scratch/c005_logs/c005_chain.sh`), which runs the baseline, the learning curve, the grid from the last-epoch start and the grid from the best start one after another with `PROCS_PER_GPU=4`; log `/export/home3/thanhdo/scratch/c005_logs/c005_chain-1131011.out`.

### Stopped by [RESEARCHER] (2026-11-30)

Job 1131011 was cancelled during the last-epoch start with 230 run files written, because the baseline is rerun with longer training (500 epochs for the per-step MLP, 400 for the 1-layer Transformer). The partial outputs are in `/export/home3/thanhdo/scratch/c005_superseded/baseline_200ep_2026-11-30/cp_size_weight_grid/from_last/`; no number from them is used. The best start never began.

## 2026-12-01: Stopped, experiment dropped

Stopped: the grid (job 1131011) was cancelled on [RESEARCHER]'s word before any start finished, and the campaign was closed on 2026-12-01 without relaunching it. No result. **Rules out.** Nothing: no fine-tune was completed. **For the campaign's question.** It stays unanswered and moves to C006 on PRM800K.
