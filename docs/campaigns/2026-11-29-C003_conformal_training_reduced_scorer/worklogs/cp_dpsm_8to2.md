# Worklog: cp_dpsm_8to2

## 2026-11-29: full run launched (Slurm job 1130285)

```
Run:      Conformal training with a learned threshold on the 8,000 / 2,000 split, both backbones: 3 set-size weights × 2 temperatures × 2 threshold step sizes × 2 learning rates, then 3 seeds at the best
Command:  sbatch -p RTXA6Kq --gres=gpu:2 -c 8 -J dpsm_8to2 -o assets/experiments/c003_conformal_training_reduced_scorer/cp_dpsm_8to2/logs/slurm-%j.out --wrap "bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_dpsm_8to2/script.sh"
Needs:    2 cards (one process each), ~0.3 hour
Writes:   assets/experiments/c003_conformal_training_reduced_scorer/cp_dpsm_8to2/{dpsm,results.json,results.md,plots}
Smoke:    passed, 96 traces, 8 sweep runs and 6 final runs of 2 epochs, 0.4 minutes, 1 card
Resume:   yes, skips finished training runs
Decides:  None (reports coverage and relative set size at α = 0.05, 0.1, 0.2 over 3 seeds beside the cross-entropy baseline)
```

- **What was run:** launched by the agent under `Launch: auto` ([RESEARCHER], 2026-11-29: "you run on autopilot now until the c003 is done"), after the cross-entropy selection verified. Depth, input and encoder width come from that selection: Qwen3.5-9B layer 24, PCA 128, width 64; Qwen3-Embedding-8B layer 27, PCA 64, width 64. Set-size weights 1, 3, 10 (reason in `cp_ce_select.md`). 48 sweep runs.
- **Result:** pending.

## 2026-11-29: result (job 1130285)

- **What was run:** job 1130285, 10.5 minutes on 2 cards: 48 sweep runs, 6 final runs, evaluation. All markers and run counts check.
- **Result:** `assets/experiments/c003_conformal_training_reduced_scorer/cp_dpsm_8to2/results.md` and `plots/`. Selected: Qwen3.5-9B at set-size weight 1, temperature 0.1, threshold step 0.05, learning rate 1e-3; Qwen3-Embedding-8B at weight 3, temperature 0.05, step 0.05, learning rate 1e-3. Test split, mean ± sd over 3 seeds, relative set size (coverage in brackets):

| Backbone | α | Cross-entropy baseline, all training data | Conformal training, learned threshold, 8,000 / 2,000 |
| --- | --- | --- | --- |
| Qwen3.5-9B | 0.05 | 0.586 ± 0.023 (0.943) | 0.607 ± 0.008 (0.944) |
| Qwen3.5-9B | 0.1 | 0.452 ± 0.006 (0.900) | 0.469 ± 0.002 (0.889) |
| Qwen3.5-9B | 0.2 | 0.307 ± 0.004 (0.808) | 0.307 ± 0.004 (0.797) |
| Qwen3-Embedding-8B | 0.05 | 0.659 ± 0.018 (0.939) | 0.699 ± 0.007 (0.939) |
| Qwen3-Embedding-8B | 0.1 | 0.541 ± 0.007 (0.889) | 0.563 ± 0.005 (0.892) |
| Qwen3-Embedding-8B | 0.2 | 0.387 ± 0.006 (0.791) | 0.389 ± 0.007 (0.796) |

- **Guardrails:** no empty sets; top-1 0.371 against 0.381 (Qwen3.5-9B) and 0.260 against 0.266 (Qwen3-Embedding-8B); on `processbench`, recalibrated relative set size at α = 0.1 is 0.418 against 0.411 and 0.531 against 0.533. The learned threshold is within 0.005 of the exact 0.9 quantile at the selected epoch in all six final runs.
- **Sensitivity (best validation relative set size at α = 0.1):** Qwen3.5-9B: weight 1 → 0.454, 3 → 0.465, 10 → 0.495; Qwen3-Embedding-8B: 3 → 0.546, 10 → 0.551, 1 → 0.555. Threshold step and temperature move it by less than 0.01; learning rate 3e-4 is worse by 0.02 to 0.04.
- **Insight:** the arm is not better than the baseline at any α on either backbone, and is worse by about 0.02 at α = 0.1 and 0.05. On Qwen3.5-9B a larger set-size weight is monotonically worse. Unlike C002, the threshold has reached its quantile by the selected epoch, so the set-size loss was acting at the right threshold and still did not help.
- **What it rules out:** that C002's null result came from the threshold lagging the quantile, from the oversized scorer, or from the 5,000 / 5,000 split. What it does not separate: the loss from the 20% cut in labelled traces (no equal-label control in this campaign).
- **For the campaign's question:** no, on this arm: the learned-threshold set-size loss does not give smaller sets than cross-entropy at valid coverage.

## 2026-11-29: post-hoc check, does the set-size loss track set size? (no GPU)

- **What was run:** `uv run python -m src.experiments.c003_conformal_training_reduced_scorer.cp_dpsm_8to2.surrogate_check`, on the saved final runs (3 seeds, test split, α = 0.1) of the cross-entropy baseline, the raw-embedding reference and both conformal arms. Asked for by [RESEARCHER] before closing.
- **Result:** `assets/experiments/c003_conformal_training_reduced_scorer/cp_dpsm_8to2/surrogate_check.md` and `.json`. Qwen3.5-9B (Qwen3-Embedding-8B in the file, same pattern):

| Model | Real relative set size | Soft size on `1 − π`, temperature 0.1 | Temperature 0.05 | Temperature 0.01 | Soft size on log-probabilities, temperature 0.5 | Top-1 | Top-3 | Top-5 | Top-8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cross-entropy baseline | 0.452 | 0.557 | 0.573 | 0.539 | 0.456 | 0.381 | 0.651 | 0.766 | 0.871 |
| Reference: raw 4,096-wide embeddings | 0.392 | 0.554 | 0.565 | 0.527 | 0.396 | 0.413 | 0.685 | 0.798 | 0.890 |
| Conformal training, learned threshold | 0.469 | 0.559 | 0.577 | 0.556 | 0.472 | 0.371 | 0.648 | 0.758 | 0.859 |
| Conformal training, in-batch quantile | 0.464 | 0.551 | 0.565 | 0.524 | 0.463 | 0.373 | 0.649 | 0.765 | 0.862 |

- **Insight:** the loss both conformal arms trained on does not measure set size. Real sizes span 0.392 to 0.469 across the four models while the soft size at temperatures 0.05 and 0.1 stays within 0.551 to 0.577 and does not even order them. The calibrated threshold is about 0.98 and scores cannot exceed 1, so 78 to 84% of all steps lie within one temperature (0.05) of the threshold, where the sigmoid is close to 0.5 and nearly linear; with a softmax the scores of a trace always sum to T − 1, so the linear part carries almost no gradient. The same soft indicator on log-probabilities (temperature 0.5) matches the real size within 0.012 on every model and backbone. It defines the same sets, so evaluation and the coverage guarantee would not change.
- **Top-k:** the conformal arms match the baseline at every k (within 0.012), so no accuracy was traded for coverage in either direction.
- **What it rules out:** reading this campaign's null result as evidence against conformal training in general. It is evidence against this surrogate at these temperatures. It also rules out a top-1 for top-k trade as an explanation of anything seen here.
- **For the campaign's question:** the answer "no gain" stands for the loss as implemented; the loss must be revised before the question can be asked again.
