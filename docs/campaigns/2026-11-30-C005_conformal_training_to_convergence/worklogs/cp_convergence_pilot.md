# Worklog: `cp_convergence_pilot`

## 2026-11-30, run 1 (Slurm job 1130955)

```
Run:      Find how many epochs the per-step MLP, the 1-layer Transformer and the linear probe need before the training losses flatten: cross-entropy from scratch for 300 epochs, then from that checkpoint 150 epochs of fine-tuning (learned threshold, in-batch quantile, and cross-entropy alone as control)
Command:  sbatch -p PA100q -w node02 --gres=gpu:3 -c 12 --mem=24G -t 01:00:00 --wrap "PROCS_PER_GPU=2 bash scripts/experiments/c005_conformal_training_to_convergence/cp_convergence_pilot/script.sh"
Needs:    3 A100 on node02, ~0.25 hours (about 0.6 GPU-hours)
Writes:   assets/experiments/c005_conformal_training_to_convergence/cp_convergence_pilot/
Smoke:    passed, 96 traces, 9 runs of 2 epochs, 1 minute, 1 card
Resume:   yes, skips finished runs
Decides:  None; it fixes the epoch counts of the other three experiments
```

Launched on [RESEARCHER]'s "go" (2026-11-30), with 3 cards instead of the 2 on the card presented, because a third A100 was free and [RESEARCHER] asked to use as many as are free. Two processes per card through a per-job CUDA MPS daemon.

**What was run.** Job 1130955 finished in 9 min 50 s on 3 A100 (about 0.5 GPU-hours). All markers are present (`.ce.done`, `.finetune.done`, `.report.done`, `.done`), with 9 runs, 9 last-epoch checkpoints and 3 figures. Qwen3.5-9B layer 24, raw 4,096-wide activations standardised per dimension, all 10,000 training traces, one seed, constant learning rate 1e-3.

**Result** (`assets/experiments/c005_conformal_training_to_convergence/cp_convergence_pilot/results.md`, figures in `plots/`).

- The per-step MLP and the 1-layer Transformer memorise the training traces. Mean training classification loss per epoch, MLP: 2.63 (epoch 1), 1.82 (5), 0.84 (25), 0.18 (50), 0.07 (100), then between 0.04 and 0.25 up to epoch 300. Transformer: 2.36, 1.73, 0.40, 0.20, 0.14, then 0.03 to 0.11. The linear probe stops at 1.80 to 1.85 from about epoch 20.
- Validation is best after 4 to 6 epochs and much worse at convergence. Test relative set size at α = 0.05 / 0.1 / 0.2, best epoch against last epoch (300): MLP 0.557 / 0.459 / 0.275 against 0.720 / 0.588 / 0.407; Transformer 0.563 / 0.450 / 0.268 against 0.743 / 0.591 / 0.398; linear probe 0.621 / 0.456 / 0.289 against 0.659 / 0.498 / 0.309. Test top-1 falls from 0.41 to 0.32 (MLP) and from 0.40 to 0.34 (Transformer).
- The 1% convergence rule is never met by the classification loss of the two non-linear scorers (change over the last 10% of epochs: 36% and 13%), because the loss is near zero and noisy: the rule measures a relative change of a quantity around 0.05. By eye the loss is flat from about epoch 60 (MLP) and 100 (Transformer).
- Fine-tunes from the epoch-300 checkpoint (log-probability set-size loss, weight 1, α = 0.1, 150 epochs): the training set-size loss starts at 0.028 to 0.030 and stays there (learned threshold 0.029 → 0.027, in-batch quantile 0.030 → 0.029). The mean trace has about 19 steps (test size 8.46 steps at relative size 0.459), so a soft relative size of 0.028 is about half a step per trace: the sets on the training traces are already at their floor. Last-epoch test relative size at α = 0.1: MLP 0.584 (learned threshold), 0.578 (in-batch quantile), 0.576 (cross-entropy continued); Transformer 0.590, 0.578, 0.609.

**Insight.** With 10,000 traces and 270,000 to 313,000 parameters on 4,096 inputs, "trained to convergence" means trained to memorisation. At that point the set-size loss has nothing left to reduce on the training traces, so fine-tuning from the last epoch gives the set-size term almost no gradient, and the fine-tunes are indistinguishable from the cross-entropy control (differences of 0.00 to 0.03 with no consistent sign, at one seed). C004's "not converged at 20 epochs" was on the way to the same place: its validation set size was already rising from epoch 9 to 16 on.

**Rules out.** Cross-entropy training beyond about 10 epochs as a way to smaller sets with these scorers at these settings (dropout 0.3, weight decay 0.1): the calibrated sets grow by 0.13 at α = 0.1 from the best epoch to epoch 300. More epochs as the reason the fine-tunes at weight 1 show no gain: both losses are flat for the whole 150 epochs. It does not rule out other weights, the probability losses, α = 0.05 and 0.2, or starting from the best-validation checkpoint.

**For the campaign's question.** Epoch counts: 300 for cross-entropy from scratch and 150 for fine-tunes are enough; the training losses are flat well before. The planned grid from the last-epoch checkpoint starts from a memorised model whose training set-size loss is at its floor, so it is expected to show nothing; the start from the best-validation checkpoint is the informative one. The convergence report should give the absolute change next to the relative one.
