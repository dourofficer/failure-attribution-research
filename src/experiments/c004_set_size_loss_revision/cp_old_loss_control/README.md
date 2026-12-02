# cp_old_loss_control

The control of campaign C004: what the set-size loss of C003 gives at each α when run in this campaign's code.

**What it does.** Six training runs on Qwen3.5-9B (layer 24, PCA 128, scorer width 64, learning rate 0.001, batch 256, 20 epochs, one seed): the learned threshold and the in-batch quantile, each trained, selected and evaluated at α = 0.05, 0.1 and 0.2. The set-size loss is the C003 one, soft membership `sigmoid((q − 1 + π_t) / τ)`, at the weight and temperature C003 selected (learned threshold: weight 1, τ 0.1, threshold step size 0.05; in-batch quantile: weight 1, τ 0.05). There is no grid: D003 rules out sweeping this loss again.

**Why.** D003 showed this loss does not track set size at α = 0.1. The control gives the same numbers at α = 0.05 and 0.2, where no training run existed, so that the new losses are compared with the old one under the same code and batch size.

**Output.** `results.md`, `results.json` and `plots/` under `assets/experiments/c004_set_size_loss_revision/cp_old_loss_control/`: per α, the cross-entropy reference of C003 and each arm with test coverage, relative set size, the difference to the reference, hit rates and the soft-against-real set-size check.

**Code.** No code of its own: `src/utils/cp_runs.py` (training), `src/utils/cp_train.py` (losses), `src/utils/cp_alpha_report.py` (evaluation and figures). Run with `bash scripts/experiments/c004_set_size_loss_revision/cp_old_loss_control/script.sh` (`SMOKE=1` for the rehearsal).
