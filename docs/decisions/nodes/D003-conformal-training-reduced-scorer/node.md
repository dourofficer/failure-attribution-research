---
id: D003
title: Conformal training with the soft set-size loss on 1 − π gives no set-size gain over cross-entropy on two backbones; the loss does not track set size and must be revised
parents: [D002]
status: worked
campaign: docs/campaigns/2026-11-29-C003_conformal_training_reduced_scorer
---

## Question

D002 could not judge the conformal-training loss: every arm was an early-stopped checkpoint of a 2.63 M-parameter scorer that memorised its training traces, selected before the learned threshold had reached its quantile, and the two set-size arms ran on one seed of a half-finished sweep. D002 left open whether conformal training helps once overfitting is slowed, larger threshold step sizes, and the in-batch differentiable-quantile variant. This node asks the same question as D002 under a changed setup: whitened PCA inputs, a smaller encoder with fixed stronger regularisation, an 8,000 / 2,000 training split, 20 epochs, batch 256 for the conformal arms, the in-batch quantile arm added, and two backbones (Qwen3.5-9B and Qwen3-Embedding-8B). It does not rerun the D002 grid on the D002 scorer and data, which D002 rules out. The answer decides whether the Work Package 1 pipeline goes to the synthetic corpus unchanged or the loss is revised first.

Kill bar: None, carried over from D002 by [RESEARCHER] on 2026-11-28.

## Ruling

Work Package 1 does not go to the synthetic corpus unchanged: the set-size loss is revised first. As implemented, conformal training gives no smaller calibrated sets than cross-entropy on either backbone, with either way of setting the threshold. Relative set size on the `actprm` test split at α = 0.1 over 3 seeds: Qwen3.5-9B 0.452 ± 0.006 for cross-entropy, 0.469 ± 0.002 for the learned threshold on the 8,000 / 2,000 split, 0.464 ± 0.004 for the in-batch quantile on all training data; Qwen3-Embedding-8B 0.541 ± 0.007, 0.563 ± 0.005 and 0.557 ± 0.005; coverage 0.89 to 0.90 throughout (`assets/experiments/c003_conformal_training_reduced_scorer/cp_ce_select/results.md`, `assets/experiments/c003_conformal_training_reduced_scorer/cp_dpsm_8to2/results.md`, `assets/experiments/c003_conformal_training_reduced_scorer/cp_inbatch_quantile/results.md`). The conformal arms are 0.02 to 0.04 worse at α = 0.05 and tie at 0.2, and a larger set-size weight is worse in three of the four sweeps. The reason is the surrogate, not the idea: the soft set size on the `1 − π` score at temperatures 0.05 and 0.1 stays at 0.551 to 0.577 for models whose real size is 0.392 to 0.469, because about 80% of all steps lie within one temperature of the threshold (about 0.98); on log-probabilities the same soft indicator matches the real size within 0.012 (`assets/experiments/c003_conformal_training_reduced_scorer/cp_dpsm_8to2/surrogate_check.md`).

## Rules out

rerunning this loss (sigmoid on `1 − π`, temperature 0.05 to 0.1) with other set-size weights, threshold step sizes or learning rates; a lagging threshold, an oversized scorer, the 5,000 / 5,000 split or the 20% label cut as explanations of D002's null result (the threshold is within 0.005 of its quantile in all 12 final runs, and the in-batch arm uses every labelled trace); post-hoc scores as a source of gain (all within 0.02 of the baseline); whitened PCA to 64 to 256 dimensions as a free reduction (raw 4,096-wide embeddings give 0.392 and 0.483, about 0.06 better, and 256 is no better than 64 or 128); a top-1 for top-k trade in these runs (top-1 to top-8 hit rates match the baseline within 0.012).

## Left open

the set-size loss computed on log-probabilities, with the gradient ratio and weights re-measured; training and selecting at α = 0.2 (every run here trained at α = 0.1); set-size weights below 1 for the in-batch arm, whose set-size gradient already matches the classification gradient at weight 1; raw embeddings as the scorer input; whether cross-step context is worth keeping (at most 0.03 over a per-step MLP); per-step sigmoids instead of a softmax over the trace, for traces with several error steps; the batch-size difference between the baseline (128) and the conformal arms (256).
