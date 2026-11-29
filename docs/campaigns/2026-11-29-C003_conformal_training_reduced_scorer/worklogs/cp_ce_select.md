# Worklog: cp_ce_select

## 2026-11-29: full run launched (Slurm job 1130284)

```
Run:      Per backbone, pick depth, reduced input (PCA 64/128/256) and encoder width with a cross-entropy scorer; gives the cross-entropy baseline, the raw 4,096-wide reference row, the per-step MLP floor, the no-retraining arms and the gradient-norm ratio of the two losses
Command:  sbatch -p RTXA6Kq --gres=gpu:4 -c 16 -J ce_select -o assets/experiments/c003_conformal_training_reduced_scorer/cp_ce_select/logs/slurm-%j.out --wrap "bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_ce_select/script.sh"
Needs:    4 cards (one process each), ~1 hour, after the PCA run
Writes:   assets/experiments/c003_conformal_training_reduced_scorer/cp_ce_select/{transformer,full_width,mlp,results.md,grad_ratio.json,plots}
Smoke:    passed, 96 traces, 14 sweep runs and 18 final runs of 2 epochs across both backbones, 0.3 minutes, 1 card
Resume:   yes, skips finished training runs
Decides:  None (selects per backbone by calibrated relative set size on validation at α = 0.1; 96 sweep runs, 32 reference runs, 8 MLP runs, 18 final runs)
```

- **What was run:** [RESEARCHER] approved the card on 2026-11-29 with one change: only the 64, 128 and 256-dimension inputs are ablated and can be selected; the raw 4,096-wide input is kept as a reference. It is now a separate arm (depth, width and learning rate swept, 3 seeds at its own best) that nothing inherits from. The smoke was rerun after the change. Job 1130284 started on `node16` once the PCA outputs verified.
- **Result:** pending.

## 2026-11-29: result (job 1130284)

- **What was run:** job 1130284, 17.8 minutes on 4 cards: 96 Transformer sweep runs, 32 raw-embedding reference runs, 8 MLP runs, 18 final runs, then evaluation. All markers and run counts check.
- **Result:** `assets/experiments/c003_conformal_training_reduced_scorer/cp_ce_select/results.md` (all α and all arms), `grad_ratio.json`, `plots/`. Selected by validation relative set size at α = 0.1: Qwen3.5-9B at 75% depth (layer 24), PCA 128, encoder width 64, learning rate 1e-3; Qwen3-Embedding-8B at 75% depth (layer 27), PCA 64, encoder width 64, learning rate 1e-3. Test split at α = 0.1, mean ± sd over 3 seeds:

| Arm | Qwen3.5-9B coverage | Qwen3.5-9B relative set size | Qwen3-Embedding-8B coverage | Qwen3-Embedding-8B relative set size |
| --- | --- | --- | --- | --- |
| Cross-entropy baseline (selected PCA input) | 0.900 ± 0.006 | 0.452 ± 0.006 | 0.889 ± 0.002 | 0.541 ± 0.007 |
| Reference: raw 4,096-wide embeddings (not selectable) | 0.898 ± 0.005 | 0.392 ± 0.022 | 0.886 ± 0.011 | 0.483 ± 0.020 |
| Floor: per-step MLP, no cross-step context | 0.898 ± 0.006 | 0.484 ± 0.004 | 0.886 ± 0.005 | 0.534 ± 0.012 |
| Floor: error-position prior | 0.905 | 0.857 | 0.905 | 0.857 |
| Floor: random scores | 0.886 ± 0.010 | 0.894 ± 0.005 | 0.886 ± 0.010 | 0.894 ± 0.005 |

- **No-retraining arms:** temperature scaling, the length-normalised log-probability score and the two adaptive-set scores all land within 0.02 of the baseline on both backbones; none is clearly better.
- **Gradient-norm ratio (classification loss over set-size loss, mean of 3 seeds):** at initialisation 29 to 34 at temperature 0.05 and 141 to 191 at 0.1; after the first epoch 5.9 and 6.0 at 0.05, 15.0 and 18.2 at 0.1; at the selected epoch 7.8 and 8.2 at 0.05, 17.1 and 20.1 at 0.1 (Qwen3.5-9B first). After initialisation the ratio is stable and almost the same on both backbones.
- **Set-size weights chosen (delegated to the agent by [RESEARCHER], 2026-11-29):** 1, 3 and 10 for both backbones and both temperatures, which is r/10, r/3 and r for r = 10. Reason: the stable ratio lies between 6 and 20 depending on temperature, 10 is its rounded middle, and the ratio is neither unstable after the first epoch nor very large, so the fallback 0.5, 1, 2 does not apply. With these weights the set-size gradient is 5 to 17% of the classification gradient at the smallest weight and 50 to 170% at the largest. The value at initialisation is ignored: the set-size gradient is close to zero while the scores are still flat.
- **Insight:** (1) the reduction costs set size: raw embeddings give 0.392 against 0.452 on Qwen3.5-9B and 0.483 against 0.541 on Qwen3-Embedding-8B, and the gap is the same at every depth on validation. (2) cross-step context adds little: the Transformer beats the per-step MLP by 0.03 on Qwen3.5-9B and not at all on Qwen3-Embedding-8B. (3) Qwen3.5-9B is the better backbone by about 0.09 at every input. (4) the selected epoch is 5 to 9 of 20 in five of six baseline runs, so the scorer still peaks early with weight decay 0.1, dropout 0.3 and the smaller encoder. (5) Qwen3-Embedding-8B covers 0.886 to 0.889 on test at α = 0.1; the 95% interval for 1,000 calibration traces is about ± 0.026, so this is inside it.
- **What it rules out:** that PCA to 64 to 256 dimensions is free on this data; that a deeper or wider reduced input closes the gap (256 is no better than 128 or 64); that the post-hoc scores matter here.
- **For the campaign's question:** the baseline to beat is 0.452 (Qwen3.5-9B) and 0.541 (Qwen3-Embedding-8B) at α = 0.1. The early peak means the conformal arms may again be selected before their set-size term has had much effect.
