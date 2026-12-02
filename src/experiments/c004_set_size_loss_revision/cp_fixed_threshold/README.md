# cp_fixed_threshold

Tests whether tracking the quantile during training matters, by holding the threshold of the set-size loss constant (campaign C004).

**What it does.** The same training as the learned-threshold arm of `cp_logprob_size_loss` (classification loss on 8,000 traces, set-size loss on log-probabilities on 2,000), except that the threshold `q` never moves. Because `π` sums to one over a trace, a fixed `q` caps a set at `1 / (1 − q)` steps: 3 steps at 0.7, 5 at 0.8, 10 at 0.9.

**Arms.** Thresholds 0.7, 0.8 and 0.9, plus the calibrated threshold of the cross-entropy baseline for each α (0.991, 0.982, 0.961 at α = 0.05, 0.1, 0.2), where the cut already sits. Training does not depend on α, but the selected epoch and weight do, so each threshold is one arm per α: 12 arms, each sweeping 3 weights (36 runs). τ is inherited from the learned-threshold selection of `cp_logprob_size_loss` at the same α. It is a single threshold treatment, not two: a constant threshold removes what distinguishes the learned threshold from the in-batch quantile.

**Output.** `results.md`, `results.json` and `plots/` (two columns) under `assets/experiments/c004_set_size_loss_revision/cp_fixed_threshold/`.

**Code.** No code of its own: `src/utils/cp_train.py` (`mode: size_fixed`), `src/utils/cp_runs.py`, `src/utils/cp_alpha_report.py`. Run with `bash scripts/experiments/c004_set_size_loss_revision/cp_fixed_threshold/script.sh` (`SMOKE=1` for the rehearsal).
