---
id: D003
title: Does conformal training shrink calibrated sets against cross-entropy on first-error traces, with a reduced scorer and two backbones?
parents: [D002]
status: open
campaign: docs/campaigns/2026-11-29-C003_conformal_training_reduced_scorer
---

## Question

D002 could not judge the conformal-training loss: every arm was an early-stopped checkpoint of a 2.63 M-parameter scorer that memorised its training traces, selected before the learned threshold had reached its quantile, and the two set-size arms ran on one seed of a half-finished sweep. D002 left open whether conformal training helps once overfitting is slowed, larger threshold step sizes, and the in-batch differentiable-quantile variant. This node asks the same question as D002 under a changed setup: whitened PCA inputs, a smaller encoder with fixed stronger regularisation, an 8,000 / 2,000 training split, 20 epochs, batch 256 for the conformal arms, the in-batch quantile arm added, and two backbones (Qwen3.5-9B and Qwen3-Embedding-8B). It does not rerun the D002 grid on the D002 scorer and data, which D002 rules out. The answer decides whether the Work Package 1 pipeline goes to the synthetic corpus unchanged or the loss is revised first.

Kill bar: None, carried over from D002 by [RESEARCHER] on 2026-11-28.
