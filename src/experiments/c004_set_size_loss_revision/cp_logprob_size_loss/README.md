# cp_logprob_size_loss

The main test of campaign C004: does a set-size loss that tracks set size beat cross-entropy?

**What it does.** Conformal training on Qwen3.5-9B (layer 24, PCA 128, scorer width 64, learning rate 0.001, batch 256, 20 epochs, one seed) with the soft set size computed on log-probabilities: a step counts as `sigmoid((log π_t − log(1 − q)) / τ)`. This defines the same sets as the C003 loss (`π_t ≥ 1 − q`) but measures the distance to the threshold as a ratio, so it follows the real set size.

**Arms.** Two ways of setting the threshold during training, the learned threshold (step size 0.05) and the in-batch quantile, each trained, selected and evaluated at α = 0.05, 0.1 and 0.2: six arms. Each sweeps 3 set-size weights × 3 temperatures (0.25, 0.5, 1), 54 runs in all. The weights are 0.1, 0.3 and 1 times the gradient-norm ratio measured by `cp_grad_ratio_new_losses`. Selection is by calibrated relative set size on validation at the arm's α.

**Output.** `results.md`, `results.json` and `plots/` (`summary.png`, `sweep.png`, one `run_<arm>.png` per arm, all in two columns) under `assets/experiments/c004_set_size_loss_revision/cp_logprob_size_loss/`. Each arm's `best.json` gives the temperature that `cp_trace_budget_penalty` and `cp_fixed_threshold` inherit.

**Code.** No code of its own: `src/utils/cp_train.py` (`size_space: log`), `src/utils/cp_runs.py`, `src/utils/cp_alpha_report.py`. Run with `bash scripts/experiments/c004_set_size_loss_revision/cp_logprob_size_loss/script.sh` (`SMOKE=1` for the rehearsal).
