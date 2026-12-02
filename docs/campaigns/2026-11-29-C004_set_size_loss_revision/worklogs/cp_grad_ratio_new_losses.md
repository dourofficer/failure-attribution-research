# Worklog: cp_grad_ratio_new_losses

## 2026-11-29: full run

```
Run:      gradient-norm ratio of the classification loss over 72 measured set-size losses along one cross-entropy run, to fix the set-size weights of C004
Command:  sbatch -p RTXA6Kq --gres=gpu:1 -c 4 -J c004_ratio -o assets/experiments/c004_set_size_loss_revision/cp_grad_ratio_new_losses/logs/slurm-%j.out --wrap "bash scripts/experiments/c004_set_size_loss_revision/cp_grad_ratio_new_losses/script.sh"   (job 1130516)
Needs:    1 A6000, ~5 minutes
Writes:   assets/experiments/c004_set_size_loss_revision/cp_grad_ratio_new_losses/{ce/sweep, grad_ratio.json, results.md, plots/ratio_qwen3_5_9b.png}
Smoke:    passed, 1 run of 2 epochs on the smoke inputs, under 1 minute, 1 card
Resume:   yes, skips the finished training run
Decides:  None (it sets the weight grids r·{0.1, 0.3, 1} of the later experiments)
```

Launched on [RESEARCHER]'s "build and run. go." (2026-11-29).

### Result

Job 1130516 finished in about 2 minutes: one cross-entropy run (batch 256, selected epoch 13 of 20), 160 logging steps, 72 measured losses. Files: `assets/experiments/c004_set_size_loss_revision/cp_grad_ratio_new_losses/results.md`, `grad_ratio.json`, `plots/ratio_qwen3_5_9b.png`.

Gradient-norm ratio r (classification over set-size) after one epoch, at τ = 0.25 / 0.5 / 1:

| Loss | Threshold | α = 0.05 | α = 0.1 | α = 0.2 |
| --- | --- | --- | --- | --- |
| mean soft set size | held constant | 0.87 / 1.01 / 1.43 | 1.09 / 1.22 / 1.60 | 2.14 / 2.10 / 2.18 |
| mean soft set size | in-batch quantile, differentiated | 0.27 / 0.30 / 0.38 | 0.27 / 0.29 / 0.37 | 0.33 / 0.35 / 0.44 |
| budget, target 60% | held constant | 0.93 / 1.07 / 1.50 | 1.42 / 1.54 / 1.94 | 9.78 / 11.5 / 9.95 |
| budget, target 70% | held constant | 0.89 / 1.03 / 1.47 | 1.17 / 1.28 / 1.65 | 3.76 / 3.38 / 2.78 |
| budget, target 80% | held constant | 0.88 / 1.02 / 1.44 | 1.10 / 1.23 / 1.62 | 2.38 / 2.23 / 2.23 |
| budget, target 60% | in-batch quantile | 0.29 / 0.32 / 0.39 | 0.32 / 0.34 / 0.42 | 1.18 / 1.33 / 1.27 |
| budget, target 70% | in-batch quantile | 0.28 / 0.30 / 0.38 | 0.28 / 0.30 / 0.38 | 0.50 / 0.48 / 0.51 |
| budget, target 80% | in-batch quantile | 0.27 / 0.30 / 0.38 | 0.27 / 0.29 / 0.37 | 0.35 / 0.37 / 0.44 |

**Insight.** The set-size loss on log-probabilities has a gradient about as large as the classification loss (r near 1 to 2 with the threshold held constant), against r of 6 to 20 for the C003 loss after one epoch. So it does push on the scorer, and weights near 1 would let it dominate. With the in-batch quantile differentiated, the set-size gradient is about three times larger still (r near 0.3). The ratio changes little with τ (a factor of 1.6 from 0.25 to 1) and grows by a factor of 1.3 to 2 by the selected epoch. The 60% budget at α = 0.2 has a weak gradient that fades over training (r of 10 after one epoch, above 100 at the selected epoch): the cross-entropy sets already average a 69% reduction there, so few traces exceed that budget.

**Weights chosen** (r at τ = 0.5 times 0.1, 0.3, 1, rounded): mean soft set size with the learned or fixed threshold 0.1, 0.3, 1 at α = 0.05 and 0.1, and 0.2, 0.6, 2 at α = 0.2; with the in-batch quantile 0.03, 0.1, 0.3 at every α. The budget arms take theirs from the budget rows when they are built.

**Rules out.** The C003 weights 1, 3 and 10 for the new loss (10 to 30 times the classification gradient in the in-batch arm); a separate weight grid per τ (the ratio moves by less than a factor of 2 across τ).

**For the campaign's question.** Nothing yet on set size; it confirms the new loss is not gradient-free, which was the C003 failure, and sets the grids of the three later experiments.
