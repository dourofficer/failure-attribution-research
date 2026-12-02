# cp_ce_recipe_grid

Cross-entropy from scratch, 12 runs of 12 epochs on the PRM800K first-error traces (seed 0, all training traces, standardised raw layer-24 activations of Qwen3.5-9B, width 64, internal dropout 0.3, batch 8, 2 warm-up epochs, AdamW). Epochs count from 1.

## Definitions

- Training loss: the mean training classification loss of each epoch. Change over the last 10% of epochs: mean of the last 10% of epochs against the mean of the 10% before (src/utils/cp_convergence.py); relative = |difference| / earlier mean, absolute = signed difference. For step decay, the same measure is also given over the epochs before the first drop of the rate only (its last 10% against the 10% before).
- Epochs of descent: the epoch, counted from 1, at which the 3-epoch centred running mean of the validation loss is lowest (the first and the last epoch average the two epochs available; ties: the earliest). It is the number of epochs of training before the smoothed validation loss reaches its minimum.
- Validation loss: mean over validation traces of −log π of the true step, model in evaluation mode, after every epoch. Its minimum (raw, not smoothed) is the lowest-validation-loss checkpoint; gap = value at the last epoch − minimum.
- Pass: the relative change of the training loss over the last 10% of epochs is below 1%, and the validation loss has at least 3 epochs of descent. Passing recipes are ranked per scorer by the validation loss at its minimum, then by the gap.
- Validation relative set size: calibrated at α on one fixed half of the validation split and measured on the other, both ways, averaged (as logged by the trainer).
- Test: calibrated on the calibration split at α, evaluated on the test split.
- Top-k: share of test traces whose true step is among the k highest-scored steps (ties count in its favour).
- *Coverage 95% interval*: percentile interval of test coverage over 1,000 bootstrap resamples of the test problems (seed 0; each resample draws as many problems as the test split has, with replacement, and keeps all their traces); the threshold calibrated on the calibration split is held fixed, so the interval is the spread due to the test problems only.

## per-step MLP: passing recipes, ranked (0 of 6 pass)

No per-step MLP recipe passes.

## 1-layer Transformer: passing recipes, ranked (0 of 6 pass)

No 1-layer Transformer recipe passes.

## per-step MLP: all runs, training and validation loss

| Peak learning rate | Schedule | Weight decay | Input dropout | Train-loss change, last 10% (rel. / abs.) | Same, before the first drop | Val. loss min | at epoch | Val. loss last | Gap last − min | Epochs of descent | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-3 | constant rate | 0.1 | 0 | 81.72% / -0.0352 | no drop | 2.6699 | 4 | 4.8766 | +2.2067 | 4 | fail: training loss still moving |
| 1e-3 | constant rate | 0.1 | 0.3 | 74.79% / -0.0759 | no drop | 2.6268 | 4 | 4.2080 | +1.5812 | 4 | fail: training loss still moving |
| 1e-3 | step decay (×0.1 after epochs 6 and 9) | 0.1 | 0 | 20.82% / -0.1692 | 19.90% / -0.3293 (epochs 1–6) | 2.6699 | 4 | 2.8178 | +0.1479 | 4 | fail: training loss still moving |
| 1e-3 | step decay (×0.1 after epochs 6 and 9) | 0.1 | 0.3 | 18.27% / -0.1910 | 21.62% / -0.3779 (epochs 1–6) | 2.6268 | 4 | 2.8331 | +0.2063 | 4 | fail: training loss still moving |
| 1e-3 | cosine decay to zero | 0.1 | 0 | 27.95% / -0.1176 | no drop | 2.6712 | 4 | 2.9491 | +0.2779 | 4 | fail: training loss still moving |
| 1e-3 | cosine decay to zero | 0.1 | 0.3 | 24.39% / -0.1472 | no drop | 2.6230 | 5 | 3.0408 | +0.4178 | 4 | fail: training loss still moving |

## per-step MLP: all runs, validation top-1 and relative set size

| Peak learning rate | Schedule | Weight decay | Input dropout | Top-1 peak | at epoch | Top-1 at min loss | Top-1 last | Rel. size α = 0.05, min loss / last | Rel. size α = 0.1, min loss / last | Rel. size α = 0.2, min loss / last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-3 | constant rate | 0.1 | 0 | 0.196 | 6 | 0.134 | 0.196 | 1.000 / 1.000 | 1.000 / 1.000 | 0.697 / 0.825 |
| 1e-3 | constant rate | 0.1 | 0.3 | 0.196 | 5 | 0.134 | 0.062 | 1.000 / 1.000 | 1.000 / 1.000 | 0.636 / 0.747 |
| 1e-3 | step decay (×0.1 after epochs 6 and 9) | 0.1 | 0 | 0.196 | 6 | 0.134 | 0.125 | 1.000 / 1.000 | 1.000 / 1.000 | 0.697 / 0.757 |
| 1e-3 | step decay (×0.1 after epochs 6 and 9) | 0.1 | 0.3 | 0.196 | 5 | 0.134 | 0.125 | 1.000 / 1.000 | 1.000 / 1.000 | 0.636 / 0.701 |
| 1e-3 | cosine decay to zero | 0.1 | 0 | 0.196 | 7 | 0.134 | 0.125 | 1.000 / 1.000 | 1.000 / 1.000 | 0.697 / 0.760 |
| 1e-3 | cosine decay to zero | 0.1 | 0.3 | 0.143 | 3 | 0.134 | 0.125 | 1.000 / 1.000 | 1.000 / 1.000 | 0.633 / 0.749 |

## per-step MLP: all runs, test relative set size and coverage

| Peak learning rate | Schedule | Weight decay | Input dropout | α = 0.05: rel. size, min loss / last | α = 0.05: coverage, min loss / last | α = 0.1: rel. size, min loss / last | α = 0.1: coverage, min loss / last | α = 0.2: rel. size, min loss / last | α = 0.2: coverage, min loss / last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-3 | constant rate | 0.1 | 0 | 1.000 / 1.000 | 1.000 / 1.000 | 0.726 / 0.873 | 1.000 / 1.000 | 0.600 / 0.684 | 0.889 / 1.000 |
| 1e-3 | constant rate | 0.1 | 0.3 | 1.000 / 1.000 | 1.000 / 1.000 | 0.692 / 0.912 | 1.000 / 1.000 | 0.686 / 0.483 | 1.000 / 0.778 |
| 1e-3 | step decay (×0.1 after epochs 6 and 9) | 0.1 | 0 | 1.000 / 1.000 | 1.000 / 1.000 | 0.726 / 0.834 | 1.000 / 1.000 | 0.600 / 0.505 | 0.889 / 0.889 |
| 1e-3 | step decay (×0.1 after epochs 6 and 9) | 0.1 | 0.3 | 1.000 / 1.000 | 1.000 / 1.000 | 0.692 / 0.623 | 1.000 / 1.000 | 0.686 / 0.498 | 1.000 / 0.889 |
| 1e-3 | cosine decay to zero | 0.1 | 0 | 1.000 / 1.000 | 1.000 / 1.000 | 0.719 / 0.745 | 1.000 / 0.889 | 0.600 / 0.480 | 0.889 / 0.778 |
| 1e-3 | cosine decay to zero | 0.1 | 0.3 | 1.000 / 1.000 | 1.000 / 1.000 | 0.653 / 0.586 | 1.000 / 0.778 | 0.621 / 0.513 | 1.000 / 0.778 |

## 1-layer Transformer: all runs, training and validation loss

| Peak learning rate | Schedule | Weight decay | Input dropout | Train-loss change, last 10% (rel. / abs.) | Same, before the first drop | Val. loss min | at epoch | Val. loss last | Gap last − min | Epochs of descent | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-3 | constant rate | 0.1 | 0 | 39.27% / -0.0095 | no drop | 2.8087 | 2 | 3.3918 | +0.5832 | 1 | fail: training loss still moving; validation loss descends 1 < 3 epochs |
| 1e-3 | constant rate | 0.1 | 0.3 | 28.69% / -0.0084 | no drop | 2.8307 | 2 | 3.6103 | +0.7796 | 3 | fail: training loss still moving |
| 1e-3 | step decay (×0.1 after epochs 6 and 9) | 0.1 | 0 | 6.87% / -0.0103 | 35.92% / -0.1449 (epochs 1–6) | 2.8087 | 2 | 2.9951 | +0.1865 | 1 | fail: training loss still moving; validation loss descends 1 < 3 epochs |
| 1e-3 | step decay (×0.1 after epochs 6 and 9) | 0.1 | 0.3 | 7.83% / +0.0144 | 31.96% / -0.1502 (epochs 1–6) | 2.8307 | 2 | 3.1092 | +0.2785 | 3 | fail: training loss still moving |
| 1e-3 | cosine decay to zero | 0.1 | 0 | 11.38% / -0.0106 | no drop | 2.8087 | 2 | 3.0397 | +0.2310 | 1 | fail: training loss still moving; validation loss descends 1 < 3 epochs |
| 1e-3 | cosine decay to zero | 0.1 | 0.3 | 4.47% / +0.0052 | no drop | 2.8307 | 2 | 3.1972 | +0.3665 | 3 | fail: training loss still moving |

## 1-layer Transformer: all runs, validation top-1 and relative set size

| Peak learning rate | Schedule | Weight decay | Input dropout | Top-1 peak | at epoch | Top-1 at min loss | Top-1 last | Rel. size α = 0.05, min loss / last | Rel. size α = 0.1, min loss / last | Rel. size α = 0.2, min loss / last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-3 | constant rate | 0.1 | 0 | 0.205 | 8 | 0.134 | 0.205 | 1.000 / 1.000 | 1.000 / 1.000 | 0.734 / 0.734 |
| 1e-3 | constant rate | 0.1 | 0.3 | 0.321 | 3 | 0.196 | 0.125 | 1.000 / 1.000 | 1.000 / 1.000 | 0.737 / 0.805 |
| 1e-3 | step decay (×0.1 after epochs 6 and 9) | 0.1 | 0 | 0.196 | 4 | 0.134 | 0.196 | 1.000 / 1.000 | 1.000 / 1.000 | 0.734 / 0.697 |
| 1e-3 | step decay (×0.1 after epochs 6 and 9) | 0.1 | 0.3 | 0.321 | 3 | 0.196 | 0.321 | 1.000 / 1.000 | 1.000 / 1.000 | 0.737 / 0.741 |
| 1e-3 | cosine decay to zero | 0.1 | 0 | 0.196 | 4 | 0.134 | 0.134 | 1.000 / 1.000 | 1.000 / 1.000 | 0.734 / 0.698 |
| 1e-3 | cosine decay to zero | 0.1 | 0.3 | 0.321 | 3 | 0.196 | 0.250 | 1.000 / 1.000 | 1.000 / 1.000 | 0.737 / 0.777 |

## 1-layer Transformer: all runs, test relative set size and coverage

| Peak learning rate | Schedule | Weight decay | Input dropout | α = 0.05: rel. size, min loss / last | α = 0.05: coverage, min loss / last | α = 0.1: rel. size, min loss / last | α = 0.1: coverage, min loss / last | α = 0.2: rel. size, min loss / last | α = 0.2: coverage, min loss / last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-3 | constant rate | 0.1 | 0 | 1.000 / 1.000 | 1.000 / 1.000 | 0.774 / 0.860 | 1.000 / 0.889 | 0.566 / 0.681 | 1.000 / 0.889 |
| 1e-3 | constant rate | 0.1 | 0.3 | 1.000 / 1.000 | 1.000 / 1.000 | 0.768 / 0.858 | 1.000 / 0.889 | 0.606 / 0.823 | 0.889 / 0.889 |
| 1e-3 | step decay (×0.1 after epochs 6 and 9) | 0.1 | 0 | 1.000 / 1.000 | 1.000 / 1.000 | 0.774 / 0.874 | 1.000 / 0.889 | 0.566 / 0.736 | 1.000 / 0.889 |
| 1e-3 | step decay (×0.1 after epochs 6 and 9) | 0.1 | 0.3 | 1.000 / 1.000 | 1.000 / 1.000 | 0.768 / 0.907 | 1.000 / 1.000 | 0.606 / 0.767 | 0.889 / 0.889 |
| 1e-3 | cosine decay to zero | 0.1 | 0 | 1.000 / 1.000 | 1.000 / 1.000 | 0.774 / 0.850 | 1.000 / 0.889 | 0.566 / 0.704 | 1.000 / 0.889 |
| 1e-3 | cosine decay to zero | 0.1 | 0.3 | 1.000 / 1.000 | 1.000 / 1.000 | 0.768 / 0.893 | 1.000 / 1.000 | 0.606 / 0.814 | 0.889 / 0.889 |

## per-step MLP: all runs, test top-k hit rates and coverage with its 95% interval over test problems

| Peak learning rate | Schedule | Weight decay | Input dropout | Checkpoint | Top-1 | Top-3 | Top-5 | Top-8 | α = 0.05: coverage (95% interval, problems) | α = 0.1: coverage (95% interval, problems) | α = 0.2: coverage (95% interval, problems) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-3 | constant rate | 0.1 | 0 | lowest val. loss | 0.444 | 0.778 | 0.778 | 0.889 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.889 (0.667–1.000) |
| 1e-3 | constant rate | 0.1 | 0 | last | 0.222 | 0.667 | 1.000 | 1.000 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| 1e-3 | constant rate | 0.1 | 0.3 | lowest val. loss | 0.444 | 0.667 | 0.778 | 0.889 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| 1e-3 | constant rate | 0.1 | 0.3 | last | 0.444 | 0.667 | 0.889 | 1.000 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.778 (0.000–1.000) |
| 1e-3 | step decay (×0.1 after epochs 6 and 9) | 0.1 | 0 | lowest val. loss | 0.444 | 0.778 | 0.778 | 0.889 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.889 (0.667–1.000) |
| 1e-3 | step decay (×0.1 after epochs 6 and 9) | 0.1 | 0 | last | 0.556 | 0.778 | 0.778 | 1.000 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.889 (0.667–1.000) |
| 1e-3 | step decay (×0.1 after epochs 6 and 9) | 0.1 | 0.3 | lowest val. loss | 0.444 | 0.667 | 0.778 | 0.889 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| 1e-3 | step decay (×0.1 after epochs 6 and 9) | 0.1 | 0.3 | last | 0.556 | 0.667 | 0.778 | 0.889 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.889 (0.667–1.000) |
| 1e-3 | cosine decay to zero | 0.1 | 0 | lowest val. loss | 0.444 | 0.778 | 0.778 | 0.889 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.889 (0.667–1.000) |
| 1e-3 | cosine decay to zero | 0.1 | 0 | last | 0.556 | 0.556 | 0.778 | 0.889 | 1.000 (1.000–1.000) | 0.889 (0.667–1.000) | 0.778 (0.000–1.000) |
| 1e-3 | cosine decay to zero | 0.1 | 0.3 | lowest val. loss | 0.444 | 0.778 | 0.778 | 1.000 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| 1e-3 | cosine decay to zero | 0.1 | 0.3 | last | 0.556 | 0.667 | 0.778 | 0.889 | 1.000 (1.000–1.000) | 0.778 (0.000–1.000) | 0.778 (0.000–1.000) |

## 1-layer Transformer: all runs, test top-k hit rates and coverage with its 95% interval over test problems

| Peak learning rate | Schedule | Weight decay | Input dropout | Checkpoint | Top-1 | Top-3 | Top-5 | Top-8 | α = 0.05: coverage (95% interval, problems) | α = 0.1: coverage (95% interval, problems) | α = 0.2: coverage (95% interval, problems) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-3 | constant rate | 0.1 | 0 | lowest val. loss | 0.333 | 0.889 | 0.889 | 0.889 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| 1e-3 | constant rate | 0.1 | 0 | last | 0.111 | 0.556 | 0.889 | 0.889 | 1.000 (1.000–1.000) | 0.889 (0.667–1.000) | 0.889 (0.667–1.000) |
| 1e-3 | constant rate | 0.1 | 0.3 | lowest val. loss | 0.222 | 0.778 | 0.778 | 0.889 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.889 (0.667–1.000) |
| 1e-3 | constant rate | 0.1 | 0.3 | last | 0.222 | 0.667 | 0.667 | 0.889 | 1.000 (1.000–1.000) | 0.889 (0.667–1.000) | 0.889 (0.667–1.000) |
| 1e-3 | step decay (×0.1 after epochs 6 and 9) | 0.1 | 0 | lowest val. loss | 0.333 | 0.889 | 0.889 | 0.889 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| 1e-3 | step decay (×0.1 after epochs 6 and 9) | 0.1 | 0 | last | 0.333 | 0.667 | 0.778 | 0.889 | 1.000 (1.000–1.000) | 0.889 (0.667–1.000) | 0.889 (0.667–1.000) |
| 1e-3 | step decay (×0.1 after epochs 6 and 9) | 0.1 | 0.3 | lowest val. loss | 0.222 | 0.778 | 0.778 | 0.889 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.889 (0.667–1.000) |
| 1e-3 | step decay (×0.1 after epochs 6 and 9) | 0.1 | 0.3 | last | 0.333 | 0.667 | 0.778 | 0.889 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.889 (0.667–1.000) |
| 1e-3 | cosine decay to zero | 0.1 | 0 | lowest val. loss | 0.333 | 0.889 | 0.889 | 0.889 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| 1e-3 | cosine decay to zero | 0.1 | 0 | last | 0.333 | 0.667 | 0.778 | 0.889 | 1.000 (1.000–1.000) | 0.889 (0.667–1.000) | 0.889 (0.667–1.000) |
| 1e-3 | cosine decay to zero | 0.1 | 0.3 | lowest val. loss | 0.222 | 0.778 | 0.778 | 0.889 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.889 (0.667–1.000) |
| 1e-3 | cosine decay to zero | 0.1 | 0.3 | last | 0.333 | 0.667 | 0.667 | 0.889 | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.889 (0.667–1.000) |

## Figures

- `plots/loss_mlp_logx.png`
- `plots/top1_size_mlp_logx.png`
- `plots/loss_mlp_linx.png`
- `plots/top1_size_mlp_linx.png`
- `plots/loss_transformer_logx.png`
- `plots/top1_size_transformer_logx.png`
- `plots/loss_transformer_linx.png`
- `plots/top1_size_transformer_linx.png`
- `plots/top_recipes_logx.png`
- `plots/top_recipes_linx.png`
