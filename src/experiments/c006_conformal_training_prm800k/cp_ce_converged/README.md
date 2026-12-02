# cp_ce_converged

The cross-entropy baseline of campaign C006 on the PRM800K first-error traces, trained with the recipe chosen from `cp_ce_recipe_grid`. It reports the test relative set size at α 0.05, 0.1 and 0.2 at the best validation epoch (lowest validation cross-entropy) and at the last epoch, for the per-step MLP, the 1-layer Transformer and the linear probe. Its last-epoch and best checkpoints are the starting points of `cp_size_weight_grid`, and its numbers are the 100% point of `cp_learning_curve`. It is a port of the C005 experiment of the same name; the code structure, the output layout and the report format are the same.

**Input.** Raw 4,096-wide activations of Qwen3.5-9B layer 24 from the cache of `cp_step_embeddings_prm800k`. Each trace takes the split recorded in the cache, and the splits are problem-disjoint. Training uses all 26,152 training traces of 5,042 problems (`train_cls` + `train_size`). Every input dimension is standardised with the statistics of those traces; the statistics are buffers of the model, so they travel with every checkpoint.

**Recipe.** Each scorer has its own block in `config.yaml` (`arms.ce_mlp`, `ce_transformer`, `ce_linear`) holding the peak learning rate, the schedule, the step-decay milestones, the weight decay, the input dropout and the number of epochs. These are placeholders until `cp_ce_recipe_grid` is read: 1e-3, constant, 0.5, 0.3, 500 epochs. The settings shared by all three scorers are width 64, 1 Transformer layer, internal dropout 0.3, batch 256, a 2-epoch warm-up, AdamW and seed 0.

**Checkpoints.** One run per scorer. Each run keeps four checkpoints: the reported *best*, which is the epoch with the lowest validation cross-entropy (one checkpoint for every α); the epoch of highest validation top-1; the epoch with the lowest calibrated validation relative set size at each α; and the last epoch. It also keeps the weights after every 50th epoch and the training loss of every optimiser step.

**Test numbers.** The threshold is calibrated on `cal` and evaluated on `test`. Several test traces share a problem, so test coverage comes with a 95% interval from 1,000 bootstrap resamples of the test problems (seed 0); all traces of a drawn problem are kept, and the calibrated threshold is held fixed. The code is `src/utils/cp_problems.py` (`bootstrap_coverage`, `conformal_hits`).

**Output** under `assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/`:

- Per scorer, `<arm>/best.json` and `<arm>/sweep/qwen3_5_9b.{json,npz,last.npz,last.pt,best_val_loss.npz,best_val_loss.pt,best_top1.npz,best_top1.pt,best_a<α>.npz,best_a<α>.pt,ep<NNNN>.pt,steps.jsonl}`.
- `results.json` has the C005 layout. It adds `recipe` per scorer and `test.coverage_ci` per checkpoint and α.
- `results.md` holds the recipe table, the convergence table and one table per α. Each α table gives, per scorer and checkpoint, the validation and test relative set size, the test coverage and its interval, the size in steps, the top-1/3/5/8 hit rates and the three soft set sizes. A list of checkpoint paths follows.
- `plots/training_curves_{logx,linx}.png`: one point per epoch, two columns. The panels are training and validation loss, validation top-1 and validation relative set size at each α; stars mark the best epoch.
- `plots/step_losses.png`: the loss of every optimiser step, over the first 20 epochs and over the whole run.
- `plots/best_vs_last.png`: test set size and coverage (with intervals) against α, and top-k against k.

**Code.** `report.py` (tests in `tests/`). Training is `src/utils/cp_runs.py` + `src/utils/cp_train.py`.

**Run.**

- Full run: `PROCS_PER_GPU=3 bash scripts/experiments/c006_conformal_training_prm800k/cp_ce_converged/script.sh` on one card.
- Rehearsal: `SMOKE=1` runs on the 70-trace smoke cache for 12 epochs. Add `GPUS=cpu` to run it without a card.
- Progress: `status.sh`.
