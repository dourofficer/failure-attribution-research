# cp_trace_budget_penalty

Tests whether an explicit per-trace budget on the set gives smaller calibrated sets than cross-entropy (campaign C004).

**What it does.** Conformal training on Qwen3.5-9B (layer 24, PCA 128, scorer width 64, learning rate 0.001, batch 256, 20 epochs, one seed) where the mean set-size term is replaced by a budget penalty. For a trace of `T` steps and a target reduction ρ, the budget is `⌈(1 − ρ)·T⌉` steps (rounded up); the loss is `max(0, soft count − budget) / T`, with the soft count on log-probabilities, `Σ_t sigmoid((log π_t − log(1 − q)) / τ)`. A trace under its budget contributes nothing.

**Arms.** Target reductions of 60, 70 and 80%, with the learned threshold and the in-batch quantile, each trained, selected and evaluated at α = 0.05, 0.1 and 0.2: 18 arms, each sweeping 3 weights (54 runs). τ is inherited from the selection of `cp_logprob_size_loss` for the same threshold and α. The weights are 0.1, 0.3 and 1 times the gradient-norm ratio of that budget measured by `cp_grad_ratio_new_losses`.

**What to expect.** The cross-entropy baseline already reduces the set by 41, 55 and 69% at α = 0.05, 0.1 and 0.2. Targets beyond what the ranking supports cannot shrink the calibrated set: calibration lowers the threshold until coverage is back. Those arms show whether the penalty then costs top-1 accuracy or coverage.

**Output.** `results.md`, `results.json` and `plots/` (two columns) under `assets/experiments/c004_set_size_loss_revision/cp_trace_budget_penalty/`.

**Code.** No code of its own: `src/utils/cp_train.py` (`size_form: budget`), `src/utils/cp_runs.py`, `src/utils/cp_alpha_report.py`. Run with `bash scripts/experiments/c004_set_size_loss_revision/cp_trace_budget_penalty/script.sh` (`SMOKE=1` for the rehearsal).
