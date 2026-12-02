# Worklog: `cp_regularisation`

## 2026-11-30, run 1 (inside holder allocation, Slurm job 1130964)

```
Run:      Compare 10 regularisation strategies under cross-entropy for 200 epochs (current settings, weight decay 0.5 and 1.0, input dropout 0.3 and 0.5, input noise 0.3, cosine learning-rate decay, and combinations) on the per-step MLP and the 1-layer Transformer, to find which keeps validation top-1 and validation set size stable instead of memorising the training traces
Command:  GPUS="0 1 2" PROCS_PER_GPU=3 bash scripts/experiments/c005_conformal_training_to_convergence/cp_regularisation/script.sh
Needs:    3 A100 on node02, ~0.25 hours
Writes:   assets/experiments/c005_conformal_training_to_convergence/cp_regularisation/
Smoke:    passed, 96 traces, 20 runs of 12 epochs, under 1 minute, 1 card
Resume:   yes, skips finished runs
Decides:  None; [RESEARCHER] picks the setting for the reruns of the baseline, the learning curve and the grid from its ranking
```

Launched on [RESEARCHER]'s word (2026-11-30: "yes help me try regularization strategies, and report me which is the most stable").

**What was run.** 20 runs of 200 epochs on 3 cards, about 12 minutes. Markers `.ce.done`, `.report.done`, `.done` present; 20 last-epoch checkpoints, 3 figures. Qwen3.5-9B layer 24, raw standardised activations, all 10,000 training traces, one seed; best checkpoint = highest validation top-1.

**Result** (`assets/experiments/c005_conformal_training_to_convergence/cp_regularisation/results.md`; figures `plots/curves_mlp.png`, `plots/curves_transformer.png`, `plots/set_size_other_alphas.png`). Validation relative set size at α = 0.1: rise from its minimum to the mean of the last 50 epochs (standard deviation over those epochs), then test relative set size at α = 0.1 at the best-top-1 checkpoint / last epoch.

| Strategy | Per-step MLP: rise (std) | MLP test, best / last | 1-layer Transformer: rise (std) | Transformer test, best / last |
| --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | +0.170 (0.011) | 0.460 / 0.611 | +0.174 (0.013) | 0.450 / 0.615 |
| weight decay 0.5 | +0.179 (0.018) | 0.461 / 0.619 | +0.209 (0.028) | 0.443 / 0.666 |
| weight decay 1.0 | +0.192 (0.017) | 0.471 / 0.612 | +0.220 (0.033) | 0.448 / 0.677 |
| input dropout 0.3 | +0.082 (0.016) | 0.432 / 0.528 | +0.066 (0.012) | 0.441 / 0.494 |
| input dropout 0.5 | +0.042 (0.007) | 0.446 / 0.472 | +0.072 (0.010) | 0.417 / 0.501 |
| input noise 0.3 | +0.126 (0.013) | 0.475 / 0.581 | +0.103 (0.014) | 0.410 / 0.564 |
| weight decay 0.5 + input dropout 0.3 | +0.076 (0.012) | 0.432 / 0.503 | +0.053 (0.017) | 0.418 / 0.488 |
| cosine decay | +0.171 (0.004) | 0.460 / 0.604 | +0.194 (0.008) | 0.450 / 0.621 |
| input dropout 0.3 + cosine decay | +0.093 (0.005) | 0.432 / 0.532 | +0.066 (0.007) | 0.440 / 0.495 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | +0.100 (0.009) | 0.432 / 0.529 | +0.064 (0.004) | 0.418 / 0.517 |

Validation top-1, drop from its peak to the last-50 mean: MLP 0.073 with current settings, 0.025 with input dropout 0.5 (peak 0.415 at epoch 37, last-50 mean 0.390), 0.039 to 0.057 for the other input-dropout arms; Transformer 0.073 with current settings and 0.057 to 0.078 for the input-dropout arms. Mean validation loss over the last 50 epochs: MLP 5.81 (current), 4.19 and 3.56 (weight decay 0.5 and 1.0), 3.07 and 2.37 (input dropout 0.3 and 0.5), against about 2.0 at the best epoch in every arm; mean training loss there 0.08 (current), 0.70 and 1.23 (input dropout 0.3 and 0.5), 0.006 (cosine decay).

**Insight.** Input dropout is the only strategy that reduces the memorisation; weight decay alone does not (rise +0.18 to +0.22, no better than the current settings, and the widest swings on the Transformer), as expected from the LayerNorm after the input projection. Cosine decay does what it should and no more: it cuts the spread of the last 50 epochs to 0.004 to 0.008 but not the rise, since it lets the training loss fall to 0.005. For the per-step MLP, input dropout 0.5 is the most stable arm on every measure (rise 0.042, last-epoch test size 0.472 against 0.611). For the Transformer the four input-dropout arms are within 0.02 of each other (rise 0.053 to 0.072); weight decay 0.5 with input dropout 0.3 ranks first, at one seed. No arm removes the overfitting: validation loss still rises after the best epoch in all of them, and the last epoch is 0.03 to 0.08 worse than the best-top-1 checkpoint even in the best arm. Input dropout also moves the best epoch later (15 to 37 instead of 4 to 7) and gives best-checkpoint sets as small as or smaller than the current settings (0.417 to 0.446 against 0.450 to 0.460 at α = 0.1).

**Rules out.** Weight decay of 0.5 or 1.0 alone, and cosine decay alone, as cures for the memorisation of these two scorers. Gaussian input noise at 0.3 as an equal of input dropout (rise 0.10 to 0.13 against 0.04 to 0.08).

**For the campaign's question.** A last-epoch checkpoint that is not a memorised model needs input dropout; with 0.5 on the MLP the last epoch is within 0.03 of the best one, so the set-size loss would have something to work on at the last-epoch start. Not tested: input dropout above 0.5, and input dropout 0.5 with cosine decay.
