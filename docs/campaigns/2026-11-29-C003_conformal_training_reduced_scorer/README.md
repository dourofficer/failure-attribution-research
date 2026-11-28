# Campaign: conformal training on first-error traces with a reduced scorer and two backbones

**Campaign:** C003   **Opened:** 2026-11-29   **Node:** D003   **Launch:** ask   **Status:** active

**Experiments folder:** `c003_conformal_training_reduced_scorer` under `src/experiments/`, `scripts/experiments/` and `assets/experiments/`

## Question

Does conformal training give smaller calibrated prediction sets than plain cross-entropy training, at valid coverage, on first-error traces? Same question as C002 ([RESEARCHER], 2026-11-28: the campaign items "should be the same as that of C002"; overfitting is something to avoid, not the subject).

## Decision

Whether the Work Package 1 pipeline (`notes/workpackages/wp1.tex`) goes to the synthetic agentic corpus unchanged, or the loss is revised first.

## Done condition

Coverage and relative set size at α = 0.05, 0.1 and 0.2 over 3 seeds, for each conformal-training arm and the cross-entropy baseline, on the `actprm` held-out test split and on `processbench`, for both backbones (Qwen3.5-9B and Qwen3-Embedding-8B).

## Kill bar

None (carried over from C002 by [RESEARCHER]'s "same as C002", 2026-11-28).

## Experiments

One row per experiment. `after` names the experiments that must finish first; rows with nothing pending there can run in parallel on disjoint cards. The request is 4 RTX A6000 cards on one node through Slurm (`~/slurm.md`).

| Experiment | Answers | After | Cards | Status |
| ---------- | ------- | ----- | ----- | ------ |
| `cp_step_embeddings_qwen3_emb8b` | Caches frozen Qwen3-Embedding-8B mean-pooled step embeddings at 25/50/75/100% depth for the same traces and task splits as C002. Qwen3.5-9B is not re-extracted: its C002 cache in `assets/experiments/c002_conformal_training_first_error_proxy/cp_step_embeddings/emb` is read as is | none | 2 | planned |
| `cp_pca_inputs` | Fits whitened PCA on training steps only, per backbone and depth, and writes the 64, 128 and 256-dimension inputs for every split | `cp_step_embeddings_qwen3_emb8b` | 1 | planned |
| `cp_ce_select` | Per backbone, picks depth, input (PCA 64/128/256 or full width 4,096) and encoder width (64 or 128) by cross-entropy on validation, at batch 128. Yields the cross-entropy baseline (3 seeds), the per-step MLP floor, the arms that need no retraining, and the gradient-norm ratio of the two losses that sets the set-size weights | `cp_pca_inputs` | 4 | planned |
| `cp_dpsm_8to2` | Conformal training with a learned threshold (Algorithm 1) on the 8,000 / 2,000 split at batch 256: 3 set-size weights × 2 temperatures × 2 threshold step sizes × 2 learning rates per backbone, then 3 seeds at the best | `cp_ce_select` | 2 | planned |
| `cp_inbatch_quantile` | Conformal training with an exact in-batch quantile (Algorithm 2, ConfTr-style) on all 10,000 training tasks at batch 256 (128 to calibrate, 128 to predict): 3 set-size weights × 2 temperatures × 2 learning rates per backbone, then 3 seeds at the best | `cp_ce_select` | 2 | planned |

## Approach

- **Method:** Work Package 1 as revised on 2026-11-29, with `|Y| = 1` (the first error step). Frozen step embeddings are reduced by whitened PCA; a 2-layer pre-norm Transformer encoder (width 64 or 128, 4 heads, feed-forward 4 × width, rotary positions) scores steps with a softmax over the trace; the score is `1 − π_t`; evaluation is vanilla split conformal prediction, discarding any training threshold. Checkpoints and settings are selected on validation by calibrated relative set size at α = 0.1, identically for every arm; 3 seeds at the best setting.
- **What changed from C002, all agreed with [RESEARCHER] on 2026-11-28 and 29:**
  - Two backbones throughout, Qwen3.5-9B and Qwen3-Embedding-8B.
  - Whitened PCA inputs (64, 128, 256) fitted on training steps only, with one full-width row per backbone as the reference.
  - A smaller encoder (width 64 or 128, against 256) and a per-step MLP with no cross-step context as the floor.
  - Weight decay 0.1 and dropout 0.3, fixed and not swept (C002: 0.01 and 0.1).
  - Training split 8,000 / 2,000 between the classification loss and the set-size loss (C002: 5,000 / 5,000), with no equal-label control.
  - 20 epochs for every arm (C002: 50).
  - Batch 128 for the cross-entropy baseline and batch 256 for both conformal-training arms (C002: 32).
  - The in-batch quantile arm is added; the fixed-threshold arm is dropped.
- **Set-size weight:** `cp_ce_select` measures the gradient-norm ratio r of the classification loss to the set-size loss (at initialisation, after one epoch, at the selected epoch). The conformal arms sweep r/10, r/3 and r; if r is unstable or very large, they sweep 0.5, 1 and 2. C002 found weight 5 visibly worse than smaller weights.
- **Values proposed by the agent and confirmed by [RESEARCHER] on 2026-11-29:** threshold step sizes 0.02 and 0.05 (at batch 256 an epoch of the 8,000 labelled traces is about 31 steps, so the threshold can fall at most 0.06 to 0.16 per epoch), and learning rates 3e-4 and 1e-3 at both batch sizes. Temperatures are 0.05 and 0.1.
- **In-batch quantile:** the exact empirical quantile of the calibration half of the batch, with gradients through the selected scores, and no empty-set hinge. Soft sorting with dispersion 0.1 (ConfTr's original choice) is kept in the work package as a design choice and is not run here.
- **Data:** the same `actprm` and `processbench` traces, filters and task assignment as C002; validation, calibration and test tasks are identical. `processbench` is evaluated recalibrated (200 random 50/50 splits) and zero-shot.
- **Setup ids:** reused: `dataset/processbench_first_error_10plus_v1`, `model/qwen3_5_9b_frozen_v1` (cached embeddings only; its `path` field points at another machine and is not used), `metric/split_cp_cov_ineff_v1`. New: `dataset/actprm_first_error_16to60_v2` (same seed and order as v1, training split 8,000 / 2,000) and `model/qwen3_embedding_8b_frozen_v1`.
- **Logging:** every 25 steps both losses, the threshold and the gradient norm of each loss, to a per-run JSONL; every epoch the exact 0.9 quantile on the labelled training split and the validation metrics. Plots are redrawn at the end of each stage and by `status.sh` during a run.
- **Guardrails reported with every number:** empty-set rate, full-set rate, top-1 hit rate, coverage by length tercile and by first-error position, and the gap between the learned threshold and the exact quantile at the selected epoch.
- **Compute:** Slurm, partition `RTXA6Kq`, `--gres=gpu:4 -c 16` on one node. Smoke runs need an allocation too (the login node has no GPU). A run waits on `.done` or `.failed`, or on the job leaving `squeue`.
- **What could invalidate the result:**
  - Checkpoints are still selected by best validation epoch. If the reduced scorer also peaks before the threshold reaches its quantile, the selected model is close to plain cross-entropy, as in C002.
  - There is no equal-label control: a gap between the learned-threshold arm and the cross-entropy baseline mixes the effect of the loss with the 20% label cut.
  - Batch size differs between the baseline (128) and the conformal arms (256).
  - Whitening is fitted on about 175,000 training steps; a backbone whose useful signal lies outside the top 256 directions is penalised, which the full-width row will show.
  - Qwen3-Embedding-8B is trained for last-token pooling of a whole text; mean-pooled per-step hidden states are outside its training use.
  - The C002 caveats on the proxy stand: `actprm` labels are probably model-judged, "earliest error" is not the counterfactual error set, and there are no agents, tool calls or long-trace windows.
