# cp_learning_curve

How the calibrated set size of the cross-entropy baseline depends on the amount of training data, in campaign C006 (PRM800K). It reports the test relative set size at α 0.05, 0.1 and 0.2, at the best and the last epoch, for subsets of 10%, 20%, 40% and 80% of the 5,042 training problems; these are the fractions C005 used for its traces. The 100% point is `cp_ce_converged`. It is a port of the C005 experiment of the same name, with problems in place of traces.

**Subsets are drawn by problem.** Several traces share one problem, so each subset is the first k problems of one seeded permutation of the training problems (seed 0), with every trace of each drawn problem. Here k = max(1, round(fraction × 5,042)). The result is 504 problems / 2,647 traces, 1,008 / 5,257, 2,017 / 10,532 and 4,034 / 20,792. A smaller subset lies inside every larger one, and no problem is split. The code is `src/utils/cp_problems.py` (`nested_problem_subset`). `run.py` hands the subset to the trainer, in place of cp_train's trace-level `train_subset`. The standardisation statistics come from the subset. Validation, calibration and test are unchanged.

**Training.** The training is as in `cp_ce_converged`, with the same per-scorer recipe block in `config.yaml`. The two blocks must be kept identical, and the report flags any difference from the recipe of the 100% point. There are 12 runs (3 scorers × 4 subsets). A smaller subset gets fewer optimiser steps per epoch, and the convergence table gives the steps per epoch.

**Test numbers.** The threshold is calibrated on `cal` and evaluated on `test`. Test coverage has a 95% interval from 1,000 bootstrap resamples of the test problems (seed 0). The top-1/3/5/8 hit rates are given at the best and the last epoch.

**Output** under `assets/experiments/c006_conformal_training_prm800k/cp_learning_curve/`:

- Per scorer, `<arm>/sweep/qwen3_5_9b_train_problems<f>.{json,subset.json,npz,last.npz,last.pt,best_val_loss.{npz,pt},best_top1.{npz,pt},best_a<α>.{npz,pt}}`. The file `subset.json` lists the drawn problems and their counts.
- `results.json` and `results.md` hold the recipe table, one table per α (problems and traces per row, best and last, secondary checkpoints) and the convergence table.
- `plots/learning_curve.png`: set size, coverage with its interval, top-1 and top-5, against the number of training problems on a log-2 axis. Each tick reads "problems / traces".
- `plots/training_curves_{logx,linx}.png`: per scorer, the training and validation loss, the validation set size at α 0.1 and the validation top-1 per epoch, one line per subset.

**Code.** `run.py` (training on a problem subset), `report.py` (tests in `tests/`).

**Run.**

- Full run: `PROCS_PER_GPU=4 bash scripts/experiments/c006_conformal_training_prm800k/cp_learning_curve/script.sh` on one card.
- Rehearsal: `SMOKE=1` runs on 6 training problems for 12 epochs. Add `GPUS=cpu` to run it without a card.
- Progress: `status.sh`.
