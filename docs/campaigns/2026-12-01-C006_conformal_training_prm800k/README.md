# Campaign: conformal training to convergence on PRM800K, with small scorers on raw activations

**Campaign:** C006   **Opened:** 2026-12-01   **Node:** D006   **Launch:** auto   **Status:** closed 2026-12-02

**Experiments folder:** `c006_conformal_training_prm800k` under `src/experiments/`, `scripts/experiments/` and `assets/experiments/`

## Question

Does cross-entropy plus a set-size loss give smaller calibrated prediction sets than cross-entropy alone, at valid coverage, on first-error traces of PRM800K with Qwen3.5-9B, when the scorer is small, reads the raw 4,096-wide activations, and is trained until the losses converge? This is the question of C005 with PRM800K in place of ActPRM ([RESEARCHER], 2026-12-01: "everything the same as c005 except for we will play with prm8k"). C005 was stopped before its set-size grid ran, because no cross-entropy recipe gave a stable training loss; this campaign therefore starts with a grid search for that recipe.

## Decision

To see whether conformal training works in our setting, or which change should be made next (as in C005, [RESEARCHER], 2026-11-30).

## Done condition

All experiments are done (as in C005).

## Kill bar

None: the experiments run fully (as in C005).

## Experiments

| Experiment | Answers | After | Cards | Status |
| ---------- | ------- | ----- | ----- | ------ |
| `cp_step_embeddings_prm800k` | Builds the problem-disjoint splits of `prm800k_first_error_10to60_v1` and caches the mean-pooled step activations of frozen Qwen3.5-9B for every kept trace. No research result; it reports trace and problem counts per split and the length statistics. | none | 4 | done → worklogs/cp_step_embeddings_prm800k.md |
| `cp_ce_recipe_grid` | Which cross-entropy recipe gives a training loss that falls and then flattens, and a validation loss that falls steadily before overfitting sets in ([RESEARCHER], 2026-12-01): per-step MLP and 1-layer Transformer × peak learning rate 1e-3, 3e-4, 1e-4 × schedule (constant, step decay ×0.1 after 50% and 75% of the epochs, cosine decay to zero) × weight decay 0.1, 0.5 × input dropout 0, 0.3 = 72 runs of 500 epochs, with training and validation loss, top-1 and set size logged every epoch. A recipe passes when the training loss changes by less than 1% over the last 10% of epochs and the validation loss falls for at least 10 epochs before its minimum; passing recipes are ranked by validation loss at the best epoch, then by the gap between the best and the last epoch. | `cp_step_embeddings_prm800k` | 4 | done → worklogs/cp_ce_recipe_grid.md |
| `cp_ce_converged` | The cross-entropy baseline with the recipe chosen from `cp_ce_recipe_grid`, for the per-step MLP, the 1-layer Transformer and a linear probe: test relative set size at each α at the best epoch (lowest validation classification loss) and at the last epoch. Its two checkpoints per scorer are the starting points of `cp_size_weight_grid`. | `cp_ce_recipe_grid` | 1 | done → worklogs/cp_ce_converged.md |
| `cp_size_weight_grid` | Whether fine-tuning the cross-entropy checkpoint with cross-entropy plus a set-size loss shrinks the calibrated sets: 2 scorers × 3 losses × 2 threshold methods × 3 α × 8 weights (0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0) = 288 runs, plus a control per scorer and α that continues with cross-entropy alone, from the last-epoch start and then from the best-epoch start. Best and last epoch of every fine-tune are reported. | `cp_ce_converged` | 4 | done → worklogs/cp_size_weight_grid.md |
| `cp_size_weight_grid_300ep` | Whether a longer set-size stage changes the answer: `cp_size_weight_grid` rerun from the best-epoch start with 300 epochs instead of 150 (step decay after epochs 150 and 225), same 288 fine-tunes and 6 controls. Added on 2026-12-01 at [RESEARCHER]'s request. | `cp_ce_converged` | 4 | dropped (stopped by [RESEARCHER] on 2026-12-01 after 3 of 294 runs; worklogs/cp_size_weight_grid_300ep.md) |
| `cp_size_long_selected` | Whether a longer set-size stage changes the reported numbers: the 24 fine-tunes selected for the report of 2026-12-01 (2 scorers × 2 threshold methods × 2 loss families × 3 α, each at its selected weight and temperature) and the 6 cross-entropy controls, rerun from the best-epoch start for 300 epochs instead of 150 (step decay after epochs 150 and 225), everything else unchanged. Added on 2026-12-01 at [RESEARCHER]'s request. | `cp_size_weight_grid` | 4 | done → worklogs/cp_size_long_selected.md |
| `cp_learning_curve` | How the cross-entropy baseline's set size depends on the number of training traces: nested subsets of the training problems, for the MLP, the Transformer and the linear probe, with the chosen recipe. | `cp_ce_recipe_grid` | 1 | done → worklogs/cp_learning_curve.md |

## Approach

**Data.** PRM800K phase 2: human ratings (+1, 0, −1) of GPT-4 solutions to MATH problems, normalised on 2026-12-01 (`data/lrm_traces/normalized/prm800k/data.jsonl`, 73,583 traces, 63,615 with an error, 10,197 problems with a failed trace). Decided by [RESEARCHER] on 2026-12-01: a trace is the full pre-generated solution (labellers stop at the first −1, so the labelled path alone would always end at the error); the label is the first step rated −1 and every other step is the other class; failed traces of 10 to 60 steps; several traces per problem are kept and the splits are by problem. Proposed by Claude and accepted: the problems that also appear in ProcessBench are dropped (734 among all failed traces, 643 after the length filter), so ProcessBench stays an external test; 1,000 problems each for test, calibration and validation after a seeded shuffle, the rest for training (5,042 problems and 26,152 traces, of which 1,200 problems are set apart as `train_size` as in C005 and merged back for cross-entropy). The upstream test split (447 problems) is not used as such. Length of the failed traces before the filter: median 13 steps, 5th to 95th percentile 6 to 26; the error is at a median index of 4, at the first step in 9% and at the last in 3% of traces.

**Clustered traces.** With a median of 3 to 4 traces per problem, calibration and test traces are clustered by problem; coverage is reported with an interval computed over problems.

**Scorers, losses, fine-tune protocol, selection.** As in C005 (`docs/campaigns/2026-11-30-C005_conformal_training_to_convergence/README.md`): per-step MLP and 1-layer Transformer of width 64 on standardised layer-24 activations, linear probe for the baseline; score `1 − π_t`; three soft set-size losses with the learned threshold and the in-batch quantile; fine-tunes of 150 epochs from the last and from the best cross-entropy checkpoint; the best cross-entropy checkpoint is the epoch of lowest validation classification loss, the best epoch of a fine-tune the one of lowest soft set-size loss on validation; one seed; batch 256; 2 warm-up epochs; internal dropout 0.3.

**Recipe search.** C005 showed that at learning rate 1e-3 the validation loss is lowest at epoch 7 to 10 and the 1% rule is met only under step decay at 200 epochs. The grid adds lower peak rates, which should stretch the descent of the validation loss, and compares three schedules at 500 epochs ([RESEARCHER], 2026-12-01). A decayed schedule flattens the training loss by shrinking the step, so every report also gives the loss change before the first drop.

**Setups.** New: `dataset/prm800k_first_error_10to60_v1`, `model/qwen3_5_9b_frozen_v2` (the same model and settings as v1 with the path of the copy on the `ccdsAAI` cluster). Reused: `dataset/processbench_first_error_10plus_v1`, `metric/split_cp_cov_ineff_v1`. ProcessBench activations are read from `assets/experiments/c002_conformal_training_first_error_proxy/cp_step_embeddings/emb`.

**Reports.** Line plots with one point per epoch ([RESEARCHER], 2026-11-30), two columns, training and validation curves of every loss, top-1, 3, 5 and 8 hit rates.

**Compute.** The free H100 of `node06` (partition `PH100q`; 4 of its 8 cards belong to another user), several processes per card. Activations: about 41,700 traces. Recipe grid: 72 runs of 500 epochs, a few GPU-hours. Set-size grid: 2 × 294 runs of 150 epochs.

**What could invalidate the result.**

- The label is the first step a human rated −1 on GPT-4's own solution; later steps are unrated, and a rating of 0 (neutral) counts as correct.
- Errors are early (median index 4 of 13 steps), so a scorer can gain from position alone; the per-step MLP sees no position, the Transformer does.
- A passing recipe under a decayed schedule is stable, not necessarily at a minimum of the loss.
- One seed; several traces per problem make the effective sample size closer to the number of problems.
- The points listed in C005 on the comparison against the continued cross-entropy control and on the form of the set-size term still apply.

## Closing summary

- **Outcome:** done condition met (all experiments done; `cp_size_weight_grid_300ep` dropped by [RESEARCHER]).
- **Result:** test relative set size at α = 0.05 / 0.1 / 0.2, one seed. Cross-entropy at its lowest-validation-loss epoch: per-step MLP (epoch 14) 0.537 / 0.394 / 0.250, 1-layer Transformer (epoch 17) 0.523 / 0.381 / 0.245 (`assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/results.json`). Cross-entropy plus a set-size loss, fine-tuned from that epoch for 300 epochs at the weight and temperature selected on validation (`assets/experiments/c006_conformal_training_prm800k/cp_size_long_selected/results.json`): in-batch quantile (ConfTr), MLP 0.550 / 0.392 / 0.250 (probability) and 0.536 / 0.395 / 0.249 (log-probability), Transformer 0.584 / 0.380 / 0.243 and 0.519 / 0.378 / 0.241; learned threshold (DPSM), MLP 0.630 / 0.395 / 0.253 and 0.535 / 0.391 / 0.252, Transformer 0.521 / 0.377 / 0.245 and 0.515 / 0.374 / 0.245. The best fine-tune is at most 0.008 below cross-entropy and several are above it. Against cross-entropy trained equally long, the in-batch quantile gives 0.02 to 0.07 smaller sets and the learned threshold gives nothing (`assets/experiments/c006_conformal_training_prm800k/cp_size_weight_grid/from_last/results.json`, `assets/experiments/c006_conformal_training_prm800k/cp_size_weight_grid/from_best/results.json`). Recipe: of 72 cross-entropy runs, 11 pass the stability rule, all with input dropout 0.3; selected learning rate 1e-4, step decay, weight decay 0.1, input dropout 0.3 (`assets/experiments/c006_conformal_training_prm800k/cp_ce_recipe_grid/results.json`). Learning curve: nearly flat at the top for the MLP and the linear probe (`assets/experiments/c006_conformal_training_prm800k/cp_learning_curve/results.json`).
- **Ruling (D006, worked):** On PRM800K first-error traces with width-64 scorers on frozen layer-24 activations of Qwen3.5-9B, the set-size losses as implemented here (soft set size on probabilities or log-probabilities, with the in-batch quantile or the learned threshold) do not give meaningfully smaller calibrated sets than cross-entropy stopped at its lowest validation loss. [RESEARCHER] will refine the set-size method; this result is the reference it has to beat.
- **Rules out:** A set-size gain of 0.01 or more over early-stopped cross-entropy in this setup, for these 3 soft-size losses, 2 threshold methods, 8 weights from 0.1 to 2 and 3 values of α, from either start; the length of the set-size stage (150 against 300 epochs) as the reason, for the selected weights and temperatures; the learned threshold in its half-batch layout as useful here; cross-entropy recipes without input dropout; more PRM800K training problems of the same kind as a route to much smaller sets. It does not rule out set-size losses in a refined form.
- **Left open:** The full set-size grid at 300 epochs with every loss at all three temperatures (576 runs), which is the ideal study and which the report of 2026-12-01 describes; only 288 runs at 150 epochs were run (log-probability at temperature 0.5, probability at 0.1 and 1) and the 24 selected ones retrained for 300 epochs. More seeds; weights above 2; a position-only baseline; one trace per problem in calibration and test; ProcessBench as an external test; a formulation with prefix labels (0 before the first error, 1 from it onwards).
