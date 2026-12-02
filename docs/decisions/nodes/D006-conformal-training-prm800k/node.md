---
id: D006
title: On PRM800K with small scorers on raw activations, the current set-size losses give at most 0.008 smaller sets than early-stopped cross-entropy; the set-size method is to be refined
parents: [D005]
status: worked
campaign: docs/campaigns/2026-12-01-C006_conformal_training_prm800k
---

## Question

D005 was stopped before its set-size grid ran: on 10,000 ActPRM traces, cross-entropy training of the small scorers overfitted after epoch 7 to 10 and no recipe gave a training loss that met the convergence rule together with a well-behaved validation loss. It left open the whole set-size grid and a cross-entropy recipe at lower learning rates. [RESEARCHER] moves the same question to PRM800K (human first-error ratings on GPT-4 solutions to MATH problems, about 26,000 training traces of 10 to 60 steps): first a grid search for a cross-entropy recipe whose training loss falls and flattens and whose validation loss falls steadily before it rises, then cross-entropy plus a set-size loss against cross-entropy alone at α = 0.05, 0.1 and 0.2, with the scorers, losses, threshold methods, weights and fine-tune protocol of D005.

Kill bar: none; set by [RESEARCHER] on 2026-12-01 (as in D005).

## Ruling

On PRM800K first-error traces with width-64 scorers on frozen layer-24 activations of Qwen3.5-9B, the set-size losses as implemented here (soft set size on probabilities or log-probabilities, with the in-batch quantile or the learned threshold) do not give meaningfully smaller calibrated sets than cross-entropy stopped at its lowest validation loss. [RESEARCHER] will refine the set-size method; this result is the reference it has to beat. Numbers: test relative set size at α = 0.05 / 0.1 / 0.2, one seed. Cross-entropy at its lowest-validation-loss epoch: per-step MLP (epoch 14) 0.537 / 0.394 / 0.250, 1-layer Transformer (epoch 17) 0.523 / 0.381 / 0.245 (`assets/experiments/c006_conformal_training_prm800k/cp_ce_converged/results.json`). Cross-entropy plus a set-size loss, fine-tuned from that epoch for 300 epochs at the weight and temperature selected on validation (`assets/experiments/c006_conformal_training_prm800k/cp_size_long_selected/results.json`): in-batch quantile (ConfTr), MLP 0.550 / 0.392 / 0.250 (probability) and 0.536 / 0.395 / 0.249 (log-probability), Transformer 0.584 / 0.380 / 0.243 and 0.519 / 0.378 / 0.241; learned threshold (DPSM), MLP 0.630 / 0.395 / 0.253 and 0.535 / 0.391 / 0.252, Transformer 0.521 / 0.377 / 0.245 and 0.515 / 0.374 / 0.245. The best fine-tune is at most 0.008 below cross-entropy and several are above it. Against cross-entropy trained equally long, the in-batch quantile gives 0.02 to 0.07 smaller sets and the learned threshold gives nothing (`assets/experiments/c006_conformal_training_prm800k/cp_size_weight_grid/from_last/results.json`, `assets/experiments/c006_conformal_training_prm800k/cp_size_weight_grid/from_best/results.json`). Recipe: of 72 cross-entropy runs, 11 pass the stability rule, all with input dropout 0.3; selected learning rate 1e-4, step decay, weight decay 0.1, input dropout 0.3 (`assets/experiments/c006_conformal_training_prm800k/cp_ce_recipe_grid/results.json`). Learning curve: nearly flat at the top for the MLP and the linear probe (`assets/experiments/c006_conformal_training_prm800k/cp_learning_curve/results.json`).

## Rules out

A set-size gain of 0.01 or more over early-stopped cross-entropy in this setup, for these 3 soft-size losses, 2 threshold methods, 8 weights from 0.1 to 2 and 3 values of α, from either start; the length of the set-size stage (150 against 300 epochs) as the reason, for the selected weights and temperatures; the learned threshold in its half-batch layout as useful here; cross-entropy recipes without input dropout; more PRM800K training problems of the same kind as a route to much smaller sets. It does not rule out set-size losses in a refined form.

## Left open

The full set-size grid at 300 epochs with every loss at all three temperatures (576 runs), which is the ideal study and which the report of 2026-12-01 describes; only 288 runs at 150 epochs were run (log-probability at temperature 0.5, probability at 0.1 and 1) and the 24 selected ones retrained for 300 epochs. More seeds; weights above 2; a position-only baseline; one trace per problem in calibration and test; ProcessBench as an external test; a formulation with prefix labels (0 before the first error, 1 from it onwards).
