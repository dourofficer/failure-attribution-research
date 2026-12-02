---
id: D005
title: Conformal training to convergence on ActPRM was stopped before the set-size grid ran; cross-entropy on raw activations overfits after epoch 7 to 10 and only step decay stabilises it
parents: [D004]
status: failed
campaign: docs/campaigns/2026-11-30-C005_conformal_training_to_convergence
---

## Question

D004 found no set-size gain from revised set-size losses with a 2-layer Transformer on 128 PCA dimensions at 20 epochs, and ruled that this is not a verdict on set-size losses because neither loss had converged. It left open training to convergence with the best and the last epoch recorded, a small MLP on the raw 4,096-wide activations, and set-size weights above equal gradient norm. This node tests cross-entropy plus a set-size loss against cross-entropy alone on Qwen3.5-9B at α = 0.05, 0.1 and 0.2, with a per-step MLP and a 1-layer Transformer on the raw activations, both threshold methods (the learned threshold of DPSM and the in-batch quantile of ConfTr), three soft set-size losses (log-probability, probability at temperature 0.1 and at 1), eight weights from 0.1 to 2.0, and the training protocol of the two reference implementations: fine-tuning a converged cross-entropy checkpoint. A cross-entropy learning curve over 1,000 to 8,000 training traces is measured alongside. The answer decides whether conformal training works in this setting or which change is made next.

Kill bar: none; set by [RESEARCHER] on 2026-11-30.

## Ruling

The campaign was stopped before the set-size grid ran, so it gives no answer on whether a set-size loss beats cross-entropy at convergence. What it settles is about cross-entropy training of small scorers on raw activations of 10,000 ActPRM traces: validation is best at epoch 7 to 10 and the model then overfits; a constant or cosine learning rate never meets the 1% rule within 500 epochs; step decay freezes the validation metrics after its second drop whatever the length. [RESEARCHER] moves the same question to PRM800K (campaign C006), starting with a grid search for a cross-entropy recipe. Test relative set size on `actprm` at α = 0.05 / 0.1 / 0.2, one seed. Cross-entropy with a constant learning rate of 1e-3 for 500 epochs (input dropout 0.3): per-step MLP, best validation-loss epoch (10) 0.562 / 0.426 / 0.275, last epoch 0.664 / 0.537 / 0.370; 1-layer Transformer, best epoch (7) 0.533 / 0.419 / 0.255, last epoch 0.651 / 0.512 / 0.305; the training loss still changes by 2.29% (MLP) and 1.24% (Transformer) over the last 10% of epochs, against the 1% rule, and validation top-1 falls from 0.423 and 0.434 at its peak (epoch 17 to 20) to 0.343 and 0.370 (`assets/experiments/c005_conformal_training_to_convergence/cp_ce_converged/`). Linear probe, 200 epochs: best 0.622 / 0.479 / 0.284, last 0.628 / 0.487 / 0.308 (same folder, run with the earlier settings). Cosine decay over 500 epochs: change 3.86% (MLP) and 12.85% (Transformer) (`assets/experiments/c005_conformal_training_to_convergence/cp_cosine_decay/`). Step decay, 1e-3 → 1e-4 → 1e-5 at 50% and 75% of the run, for 200 / 500 / 1,000 epochs: change 0.21% / 1.10% / 1.75% (MLP) and 1.38% / 3.20% / 3.37% (Transformer); last-epoch test size at α = 0.1 is 0.523 / 0.526 / 0.526 (MLP) and 0.497 / 0.492 / 0.510 (Transformer), the best epoch is the same in all three (0.426 and 0.419), and validation top-1 and set size are flat after the second drop (`assets/experiments/c005_conformal_training_to_convergence/cp_step_decay/`). Regularisation under cross-entropy, 200 epochs: only input dropout reduces the memorisation; weight decay alone and cosine decay alone do not (`assets/experiments/c005_conformal_training_to_convergence/cp_regularisation/`). No conformal fine-tune of the grid finished, so there is no number for the campaign's question.

## Rules out

Longer cross-entropy training (up to 1,000 epochs) as a way to reach convergence under the 1% relative rule with input dropout; cosine decay as a way to meet that rule; weight decay alone and Gaussian input noise as cures for the memorisation; schedule length as a lever on the best checkpoint or on the last-epoch set size under step decay (differences at most 0.02). It does not rule out set-size losses: no fine-tune was completed.

## Left open

The whole set-size grid from the last-epoch and the best-epoch start; the learning curve with the final settings; a cross-entropy recipe whose training loss flattens and whose validation loss falls steadily before it rises (learning rates below 1e-3 were not tested); a convergence criterion that works with input dropout (the relative rule gets harder as the loss gets lower); a third learning-rate drop for the Transformer.
