# cp_grad_ratio_new_losses

Measures how strong each new set-size loss is next to the classification loss, so that the later experiments of campaign C004 can pick their set-size weights.

**What it does.** One cross-entropy run of the scorer selected in C003 (Qwen3.5-9B layer 24, PCA 128, width 64, learning rate 0.001, batch 256, 20 epochs). Every 5 optimiser steps, 72 set-size losses are measured on the current batch without being trained on, and the gradient norm of each is logged beside that of the classification loss.

**The measured losses.** All use the soft membership `sigmoid((log π_t − log(1 − q)) / τ)`:

- the mean soft set size, at τ = 0.25, 0.5, 1;
- the per-trace budget penalty at target reductions of 60, 70 and 80%, at the same three τ;
- each at α = 0.05, 0.1, 0.2, and with the threshold either held constant at the batch quantile (the learned-threshold and fixed-threshold arms) or taken as the differentiated in-batch quantile of half the batch (the in-batch arm).

**Output.** `grad_ratio.json`, `results.md` and `plots/ratio_qwen3_5_9b.png` under `assets/experiments/c004_set_size_loss_revision/cp_grad_ratio_new_losses/`. The ratio `r` is the classification gradient norm over the set-size gradient norm. The weights of the later experiments are `r` after one epoch times 0.1, 0.3 and 1.

**Code.** `ratios.py` (windows, weight rule, table, figure); the probes are computed by `src/utils/cp_train.py` (`probes`). Run with `bash scripts/experiments/c004_set_size_loss_revision/cp_grad_ratio_new_losses/script.sh` (`SMOKE=1` for the rehearsal).
