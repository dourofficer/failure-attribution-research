# Worklog: cp_inbatch_quantile

## 2026-11-29: full run launched (Slurm job 1130286)

```
Run:      Conformal training with an exact in-batch quantile on all 10,000 training tasks, both backbones: 3 set-size weights × 2 temperatures × 2 learning rates, then 3 seeds at the best
Command:  sbatch -p RTXA6Kq --gres=gpu:2 -c 8 -J inbatch_quantile -o assets/experiments/c003_conformal_training_reduced_scorer/cp_inbatch_quantile/logs/slurm-%j.out --wrap "bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_inbatch_quantile/script.sh"
Needs:    2 cards (one process each), ~0.3 hour
Writes:   assets/experiments/c003_conformal_training_reduced_scorer/cp_inbatch_quantile/{inbatch,results.json,results.md,plots}
Smoke:    passed, 96 traces, 4 sweep runs and 6 final runs of 2 epochs, 0.8 minutes, 1 card
Resume:   yes, skips finished training runs
Decides:  None (reports coverage and relative set size at α = 0.05, 0.1, 0.2 over 3 seeds beside the cross-entropy baseline)
```

- **What was run:** launched by the agent under `Launch: auto` ([RESEARCHER], 2026-11-29: "you run on autopilot now until the c003 is done"), after the cross-entropy selection verified. Depth, input and encoder width come from that selection: Qwen3.5-9B layer 24, PCA 128, width 64; Qwen3-Embedding-8B layer 27, PCA 64, width 64. Set-size weights 1, 3, 10 (reason in `cp_ce_select.md`). 24 sweep runs.
- **Result:** pending.

## 2026-11-29: result (job 1130286)

- **What was run:** job 1130286, 5.4 minutes on 2 cards: 24 sweep runs, 6 final runs, evaluation. All markers and run counts check.
- **Result:** `assets/experiments/c003_conformal_training_reduced_scorer/cp_inbatch_quantile/results.md` and `plots/`. Selected on both backbones: set-size weight 1, temperature 0.05, learning rate 1e-3. Test split, mean ± sd over 3 seeds, relative set size (coverage in brackets):

| Backbone | α | Cross-entropy baseline, all training data | Conformal training, in-batch quantile, all training data |
| --- | --- | --- | --- |
| Qwen3.5-9B | 0.05 | 0.586 ± 0.023 (0.943) | 0.603 ± 0.011 (0.944) |
| Qwen3.5-9B | 0.1 | 0.452 ± 0.006 (0.900) | 0.464 ± 0.004 (0.895) |
| Qwen3.5-9B | 0.2 | 0.307 ± 0.004 (0.808) | 0.307 ± 0.008 (0.803) |
| Qwen3-Embedding-8B | 0.05 | 0.659 ± 0.018 (0.939) | 0.678 ± 0.003 (0.939) |
| Qwen3-Embedding-8B | 0.1 | 0.541 ± 0.007 (0.889) | 0.557 ± 0.005 (0.894) |
| Qwen3-Embedding-8B | 0.2 | 0.387 ± 0.006 (0.791) | 0.396 ± 0.012 (0.803) |

- **Guardrails:** no empty sets; top-1 0.373 against 0.381 and 0.254 against 0.266; on `processbench`, recalibrated relative set size at α = 0.1 is 0.425 against 0.411 and 0.534 against 0.533. The mean in-batch quantile is within 0.003 of the exact 0.9 quantile on the training tasks at the selected epoch.
- **Sensitivity (best validation relative set size at α = 0.1):** weight 1 → 0.465, 3 → 0.468, 10 → 0.514 on Qwen3.5-9B; 1 → 0.540, 3 → 0.563, 10 → 0.604 on Qwen3-Embedding-8B. Temperature moves it by less than 0.005.
- **Insight:** the arm is not better than the baseline at any α on either backbone, and is worse by 0.01 to 0.02 at α = 0.1 and 0.05. A larger set-size weight is monotonically worse on both backbones, so the smallest weight wins by being closest to plain cross-entropy. This arm uses all 10,000 labelled traces, so the label cut is not the reason. It selects later epochs (11 to 19) than the baseline (5 to 16).
- **What it rules out:** that the learned-threshold arm fell short only because it trains the classifier on 20% fewer labels, or because its threshold is carried across batches.
- **For the campaign's question:** no, on this arm too. Both conformal-training arms, on both backbones, give sets that are the same size or slightly larger than cross-entropy at the same coverage.
