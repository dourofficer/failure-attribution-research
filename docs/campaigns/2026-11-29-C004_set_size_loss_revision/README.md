# Campaign: a set-size loss that tracks set size, for conformal training on first-error traces

**Campaign:** C004   **Opened:** 2026-11-29   **Node:** D004   **Launch:** ask   **Status:** closed 2026-11-30

**Experiments folder:** `c004_set_size_loss_revision` under `src/experiments/`, `scripts/experiments/` and `assets/experiments/`

## Question

Does a set-size loss that tracks set size give smaller calibrated prediction sets than plain cross-entropy training, at valid coverage, on first-error traces with Qwen3.5-9B? Three revised losses are tested, each at α = 0.05, 0.1 and 0.2: the soft set size computed on log-probabilities, a per-trace budget penalty, and the log-probability loss with a fixed threshold. The first two are run with both ways of setting the threshold during training: the learned threshold (DPSM) and the in-batch quantile (ConfTr).

## Decision

If an arm wins, that loss becomes the conformal-training recipe carried to the synthetic corpus of Work Package 1. If none does, the set-size-loss line closes and work moves to the features, since raw 4,096-wide embeddings bought 0.06 of relative set size in C003.

## Done condition

The table of test relative set size for every arm at each α against cross-entropy, at one seed. The cross-entropy reference is the C003 three-seed mean on Qwen3.5-9B: 0.586 (α = 0.05), 0.452 (α = 0.1), 0.307 (α = 0.2), from `assets/experiments/c003_conformal_training_reduced_scorer/cp_ce_select/results.md`.

## Kill bar

No arm beats cross-entropy by at least 0.02 of test relative set size at any α. Then the set-size-loss line closes with no rescue run.

## Experiments

| Experiment | Answers | After | Cards | Status |
| ---------- | ------- | ----- | ----- | ------ |
| `cp_grad_ratio_new_losses` | The gradient-norm ratio of the classification loss over each new set-size loss, at initialisation and after epoch one: the log-probability loss at τ = 0.25, 0.5, 1 and the budget penalty at targets 60, 70, 80%, per threshold variant and α. It fixes the weight grids as `r·{0.1, 0.3, 1}`. | none | 1 | done → worklogs/cp_grad_ratio_new_losses.md |
| `cp_old_loss_control` | What the C003 loss (sigmoid on `1 − π`) gives at each α in this campaign's code: C003-selected weight and τ, 2 threshold variants × 3 α, no grid. | none | 1 | done → worklogs/cp_old_loss_control.md |
| `cp_logprob_size_loss` | Whether the soft set size on log-probabilities, `sigmoid((log π_t − log(1 − q)) / τ)`, beats cross-entropy: 2 threshold variants × 3 α × 3 weights × 3 τ (0.25, 0.5, 1). | `cp_grad_ratio_new_losses` | 4 | done → worklogs/cp_logprob_size_loss.md |
| `cp_trace_budget_penalty` | Whether a per-trace budget beats cross-entropy: classification loss plus `max(0, soft count − ⌈(1 − ρ)·T⌉)` only, with target reduction ρ = 60, 70, 80%: 2 threshold variants × 3 α × 3 targets × 3 weights, τ taken from the selection of `cp_logprob_size_loss`. | `cp_grad_ratio_new_losses`, `cp_logprob_size_loss` | 4 | done → worklogs/cp_trace_budget_penalty.md |
| `cp_fixed_threshold` | Whether tracking the quantile during training matters: the log-probability loss with a constant threshold, at 0.7, 0.8, 0.9 and at the cross-entropy baseline's calibrated threshold for each α, × 3 weights, τ taken from the selection of `cp_logprob_size_loss`. One arm, since a constant threshold removes the difference between the two variants. | `cp_grad_ratio_new_losses`, `cp_logprob_size_loss` | 1 | done → worklogs/cp_fixed_threshold.md |

## Approach

**Method.** The score is `1 − π_t`, with `π` a softmax over the steps of one trace; a step is in the set when `π_t ≥ 1 − q`. C003 showed that the soft set size on `1 − π` at τ = 0.05 to 0.1 does not track the real set size (D003). The revised loss measures the distance to the threshold in log-probability, which defines the same sets, matches the real size within 0.012 at τ = 0.5 on the C003 models, and is linear in the logits. The budget penalty is built on the same soft count and replaces the mean set-size term; the target count per trace is rounded up. The fixed-threshold arm uses the layout of the learned-threshold arm with the threshold never updated; because `π` sums to one, a fixed threshold `q` caps a set at `1 / (1 − q)` steps.

**Fixed everywhere.** Qwen3.5-9B layer 24, whitened PCA to 128 dimensions, 2-layer Transformer scorer of width 64, learning rate 1e-3, 20 epochs, weight decay 0.1, dropout 0.3, batch 256, the 8,000 / 2,000 split, threshold step size 0.05, one seed ([RESEARCHER], 2026-11-29: "keep 1 seed settings everywhere"). Every conformal arm is trained, selected and evaluated at the same α; selection is by calibrated relative set size on validation. The cross-entropy baseline is not retrained.

**Setups.** `dataset/actprm_first_error_16to60_v2`, `dataset/processbench_first_error_10plus_v1`, `model/qwen3_5_9b_frozen_v1`, `metric/split_cp_cov_ineff_v1`. No new setup file. The PCA inputs, the cross-entropy selection and the baseline logits are read by path from `assets/experiments/c003_conformal_training_reduced_scorer/`.

**Reports.** Every experiment reports its plots, laid out in two columns ([RESEARCHER], 2026-11-29). Every report also carries the soft-against-real set-size check and the top-1, 3, 5 and 8 hit rates, which is how C003's failure was found.

**Compute.** About 150 training runs, roughly 1.5 GPU-hours, at most 5 A6000 at once.

**What could invalidate the result.**

- One seed: C003's seed spread was 0.002 to 0.007, so a gain between 0.02 and about 0.03 is flagged as needing more seeds before it is called a win.
- The sharpening shortcut: with the learned threshold, the model can lower the soft size by sharpening every trace, which lowers the threshold and leaves the calibrated sets unchanged.
- Budget targets of 70 and 80% are beyond what the baseline ranking supports at α = 0.05 and 0.1 (baseline reductions are 41, 55 and 69%), and the fixed threshold 0.7 caps sets at 3 steps, where top-3 covers 0.65. These arms may trade coverage or top-1 accuracy rather than shrink the sets.
- The weights depend on the gradient-norm ratio measured in `cp_grad_ratio_new_losses`; if the ratio moves by more than an order of magnitude during training, a fixed weight is a weak control of the balance.

## Closing summary

- **Outcome:** kill bar reached: no arm beats cross-entropy by 0.02 of test relative set size at any α.
- **Result:** Test relative set size on `actprm`, one seed, each arm trained, selected and evaluated at its own α; cross-entropy reference 0.586 / 0.452 / 0.307 at α = 0.05 / 0.1 / 0.2 (C003, three seeds). Old loss on `1 − π`: learned threshold 0.616 / 0.471 / 0.298, in-batch quantile 0.578 / 0.463 / 0.311 (`assets/experiments/c004_set_size_loss_revision/cp_old_loss_control/results.md`). Log-probability loss: learned threshold 0.614 / 0.472 / 0.314, in-batch quantile 0.604 / 0.442 / 0.294 (`assets/experiments/c004_set_size_loss_revision/cp_logprob_size_loss/results.md`). Per-trace budget at target reductions 60 / 70 / 80%: learned threshold 0.637 / 0.636 / 0.635 at α = 0.05, 0.480 / 0.468 / 0.477 at 0.1, 0.293 / 0.307 / 0.304 at 0.2; in-batch quantile 0.593 / 0.592 / 0.600, 0.443 / 0.457 / 0.448, 0.306 / 0.303 / 0.305 (`assets/experiments/c004_set_size_loss_revision/cp_trace_budget_penalty/results.md`). Fixed threshold 0.7 / 0.8 / 0.9: 0.615 / 0.609 / 0.616 at α = 0.05, 0.470 / 0.474 / 0.471 at 0.1, 0.311 / 0.308 / 0.316 at 0.2; at the baseline's calibrated threshold 0.619, 0.469, 0.302 (`assets/experiments/c004_set_size_loss_revision/cp_fixed_threshold/results.md`). None of the 42 arms gains 0.02; the best is −0.014 (budget 60%, learned threshold, α = 0.2) at coverage 0.791 against 0.808. Top-1 is 0.37 to 0.40 and top-5 0.75 to 0.77 in every arm. Gradient-norm ratio of the classification loss over the log-probability set-size loss after one epoch: 0.87 to 2.2 with the threshold held constant, 0.27 to 0.44 with the in-batch quantile (`assets/experiments/c004_set_size_loss_revision/cp_grad_ratio_new_losses/results.md`). Convergence, from the six log-probability final runs (`assets/experiments/c004_set_size_loss_revision/cp_logprob_size_loss/<arm>/final/`): the training losses are still falling at epoch 20 (learned threshold, α = 0.1: classification 1.93 → 1.79 and soft set size 0.381 → 0.325 from epoch 9 to epoch 20), while validation relative set size is lowest at epoch 9 to 16 and worse at the last epoch in all six arms (0.443 → 0.460 in the same run).
- **Ruling (D004, failed):** With a 2-layer Transformer scorer on 128 PCA dimensions of Qwen3.5-9B layer 24, trained for 20 epochs, no revised set-size loss gives smaller calibrated sets than cross-entropy. On the advice of [RESEARCHER]'s professor (2026-11-30) this is not taken as evidence against set-size losses, because neither the classification loss nor the set-size loss had converged when training stopped. The consequence planned in this campaign's Decision (close the set-size-loss line and move to the features) is therefore not applied. The next campaign uses a small MLP encoder directly on the 4,096-wide activations, with no more complex architecture for now, and trains until both losses converge, recording the best and the last epoch.
- **Rules out:** only what does not depend on training length: rerunning the old loss on `1 − π` as a control; a set-size term too weak to matter as the explanation of the null result (its gradient norm is 1 to 3 times the classification gradient at the largest weights); quantile tracking as the missing ingredient at 20 epochs (a fixed threshold gives the same sets as the learned threshold and the in-batch quantile); a top-1 for top-k trade (hit rates are unchanged). It does not rule out set-size losses: every "no gain" number here is for 20 epochs with selection at the best validation epoch.
- **Left open:** training until both losses converge, with the best and the last epoch recorded; a small MLP encoder directly on the raw 4,096-wide activations; set-size weights above equal gradient norm (the selected weight is the largest of its grid in 5 of 6 log-probability arms, with validation set size moving 0.000 to 0.009 across the grid); whether the sets are large because of label ambiguity or weak features; training the representation, the setting in which ConfTr and DPSM report their gains (ConfTr reports 1.8 to 3.1% on frozen ResNet features with the threshold score); per-step sigmoids on traces with several error steps.
