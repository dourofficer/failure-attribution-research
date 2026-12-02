# Worklog: cp_ce_recipe_grid

## 2026-12-01: launch (job 1131048)

```
Run:      72 cross-entropy runs of 500 epochs (2 scorers x 3 peak learning rates x 3 schedules x 2 weight decays x 2 input dropouts) on all 26,152 PRM800K training traces, to find a recipe whose training loss converges and whose validation loss falls before it rises
Command:  PROCS_PER_GPU=4 bash scripts/experiments/c006_conformal_training_prm800k/cp_ce_recipe_grid/script.sh   (Slurm job 1131048: sbatch -p PH100q -w node06 --gres=gpu:4 -c 32 --mem=200G -t 08:00:00)
Needs:    4 H100 on node06 (16 processes through MPS), ~1.5 to 3 h
Writes:   assets/experiments/c006_conformal_training_prm800k/cp_ce_recipe_grid/ (ce/sweep/, results.json, results.md, plots/)
Smoke:    passed, 12 runs of 12 epochs on 70 traces, about 2 minutes, 1 H100
Resume:   yes, skips finished runs (<tag>.json)
Decides:  a recipe passes when the training loss changes by less than 1% over the last 10% of epochs and the validation loss falls for at least 10 epochs before its minimum; passing recipes are ranked by validation loss at the best epoch, then by the gap from best to last
```

## 2026-12-01: result (job 1131048, completed in 1 h 09 min)

**What was run.** All 72 runs of 500 epochs, then the report. Verified: 72 run files, `results.json`, `results.md` and 10 figures in `plots/`.

**Result.** `assets/experiments/c006_conformal_training_prm800k/cp_ce_recipe_grid/results.md` (tables of all runs), `results.json`, `plots/`.

- 11 of 72 recipes pass the rule (training loss change below 1% over the last 10% of epochs and at least 10 epochs of validation-loss descent): 5 of 36 for the per-step MLP, 6 of 36 for the 1-layer Transformer. All 11 use input dropout 0.3.
- Without input dropout no recipe passes: validation loss is lowest at epoch 4 to 6 and reaches 3.2 to 7.2 at epoch 500.
- With input dropout 0.3 the validation loss is lowest at epoch 6 to 17 (later for a lower peak rate: 6 to 9 at 1e-3, 9 to 12 at 3e-4, 14 to 17 at 1e-4) and then rises to 2.0 to 3.4 at epoch 500. The minimum itself hardly depends on the recipe: 1.805 to 1.816 for the MLP, 1.792 to 1.807 for the Transformer.
- Test relative set size at the lowest-validation-loss epoch, α = 0.05 / 0.1 / 0.2: MLP 0.534 to 0.546 / 0.389 to 0.404 / 0.250 to 0.254; Transformer 0.513 to 0.526 / 0.379 to 0.385 / 0.243 to 0.247 (input dropout 0.3). At the last epoch: MLP 0.594 to 0.664 / 0.441 to 0.512 / 0.279 to 0.343; Transformer 0.591 to 0.704 / 0.451 to 0.550 / 0.295 to 0.352.
- Cosine decay passes once in 24 runs (Transformer, 1e-4, weight decay 0.1, at 0.99%). Step decay gives the flattest training loss at the end (0.24 to 0.87% in its passing runs).

**Recipe chosen (by Claude, on [RESEARCHER]'s instruction of 2026-12-01 to pick one per scorer with reasons).** Peak learning rate 1e-4, step decay ×0.1 after epochs 250 and 375, weight decay 0.1, input dropout 0.3, 500 epochs, for both scorers.

- Per-step MLP: this is rank 1 of the rule (validation loss 1.8054 at epoch 14, 17 epochs of descent, the longest of any MLP recipe; training loss change 0.48%; test set size 0.537 / 0.394 / 0.250 at the best epoch and 0.633 / 0.482 / 0.317 at the last).
- 1-layer Transformer: this is rank 5 of the rule, not rank 1, and the departure is deliberate. Rank 1 (3e-4, constant, weight decay 0.5) passes only at the edge of both conditions (0.94% against 1%, 10 epochs of descent against 10) and has a clearly worse last epoch (0.662 / 0.509 / 0.333). The chosen recipe has 21 epochs of descent, the flattest training loss of the whole grid among passing runs (0.24%), and the best last epoch of the passing Transformer recipes (0.597 / 0.451 / 0.295). It costs 0.012 of validation loss at the minimum (1.8068 against 1.7948), which does not show in test set size at the best epoch (0.523 / 0.381 / 0.245 against 0.515 / 0.379 / 0.247). The last epoch matters because it is one of the two starting points of the set-size fine-tuning.
- One recipe for both scorers also keeps the scorer comparison free of a recipe difference. The linear probe was not in the grid and takes the same recipe.

**Insight.** The shape [RESEARCHER] asked for is only partly reached. The validation loss does fall steadily first (14 to 21 epochs at the chosen recipe, against 7 to 10 in C005) and the training loss does flatten, but after its minimum the validation loss still rises for the remaining 480 epochs (to about 2.7), as in C005. Learning rate, schedule and weight decay move when the minimum comes, not how low it is or what follows; only input dropout changes the amount of memorisation. 2.6 times more training traces than ActPRM did not remove the pattern.

**Rules out.** Learning rate (1e-3 to 1e-4), schedule (constant, step, cosine) and weight decay (0.1, 0.5) as ways to get a lower validation minimum or to stop the later rise, for width-64 scorers on raw 4,096-wide activations; training without input dropout; cosine decay to zero as a way to meet the 1% rule in 500 epochs.

**Meaning for the question.** The baseline for the set-size comparison is fixed: best epoch about 0.39 (MLP) and 0.38 (Transformer) of test relative set size at α = 0.1, last epoch about 0.48 and 0.45. A converged cross-entropy model on this data is an overfit one, so the set-size fine-tuning is tested from both an overfit start (last) and an early start (best).

**Not yet in the report.** The top-3, 5 and 8 hit rates and coverage intervals over problems; they are in the report of `cp_ce_converged` for the chosen recipe.

## 2026-12-01: report extended (no retraining)

**What was run.** The report stage only, on the login node: it now adds the test top-1, 3, 5 and 8 hit rates and a 95% interval of test coverage (bootstrap over the 1,000 test problems, 1,000 resamples, threshold calibrated once on the calibration split) for all 72 runs and both checkpoints. All 3,619 earlier values in `results.json` are unchanged and the 10 figures are byte-identical.

**Result.** `assets/experiments/c006_conformal_training_prm800k/cp_ce_recipe_grid/results.md` (new tables per scorer) and `results.json` (`test_hits`, `coverage_ci`). For the chosen recipe, lowest-validation-loss epoch / last epoch: MLP top-1 0.439 / 0.375, top-3 0.715 / 0.665, top-5 0.842 / 0.800, top-8 0.926 / 0.905; Transformer top-1 0.439 / 0.397, top-3 0.721 / 0.669, top-5 0.846 / 0.802, top-8 0.928 / 0.902. Test coverage at α = 0.05 / 0.1 / 0.2 is 0.948 to 0.951 / 0.896 to 0.905 / 0.799 to 0.805, and every interval (half-width about 0.006 to 0.012) contains 1 − α.

**Insight.** Training past the validation minimum costs 4 to 6 points of top-1 and 2 to 5 points of top-3 to top-8, at unchanged coverage.

**Rules out.** Miscoverage from several traces per problem as a concern at this test size: the problem-level intervals contain the target at every α.

**Meaning for the question.** This closes the item noted as missing in the previous entry.
