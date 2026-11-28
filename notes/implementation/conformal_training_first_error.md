# Conformal training on first-error traces: setting, algorithm and how to read the training curves

Written 2026-11-28 as a reference for campaign C002 (decision node D002, closed `worked`). It records what was run, the algorithm as implemented, the selected hyperparameters, and the explanation of the best run's training curves. Sources are listed at the end; every number here comes from those files.

## 1. In one paragraph

A small Transformer scores each step of a failed reasoning trace, and split conformal prediction turns the scores into a set of steps that contains the first error step with probability at least 1 − α. Conformal training adds a loss that shrinks those sets during training, with a threshold `q` learned alongside the model. On this proxy it gave no clear gain over plain cross-entropy. The reason visible in the curves is that the scorer memorises its training half within about 10 epochs, the best checkpoint is at epoch 2, and the threshold is learned on the memorised half.

## 2. Data setting

**Task.** Given a failed trace of T steps, output a set of steps that contains the first error step. The label is a single step (`|Y| = 1`).

**Training and test data: `actprm`** (`setup/dataset/actprm_first_error_16to60_v1.yaml`)

- Failed traces with 16 to 60 steps, one trace per task, splits disjoint by `task_id`, seed 20261128.
- Of 338,922 failed traces seen, 303,924 are shorter than 16 steps, 569 are longer than 60 (steps of a few characters each, broken segmentation) and 2 have a blank step. 32,778 tasks remain; 13,000 are used.
- No balancing of the error position.

| Split | Tasks | Used for |
| --- | --- | --- |
| Training half 1 (`train_cls`) | 5,000 | classification loss, and the threshold update |
| Training half 2 (`train_size`) | 5,000 | set-size loss (labels unused) |
| Validation (`val`) | 1,000 | choosing hyperparameters and the checkpoint |
| Calibration (`cal`) | 1,000 | the conformal threshold at test time |
| Test (`test`) | 1,000 | reported coverage and set size |

**External test: `processbench`** (`setup/dataset/processbench_first_error_10plus_v1.yaml`). All 527 failed tasks with 10 or more steps, human earliest-error labels, unbalanced. Evaluated after recalibration (200 random 50/50 calibration/test splits) and zero-shot with the `actprm` threshold.

**Step embeddings** (`setup/model/qwen3_5_9b_frozen_v1.yaml`). Frozen Qwen3.5-9B, text decoder only. The trace is formatted as `Problem:\n{prompt}\n\n` followed by one `Step {k}:\n{step}\n\n` block per step; hidden states are mean-pooled over the tokens of each step's text. Four depths are cached (hidden states 8, 16, 24, 32; width 4,096). All arms use hidden state 32, the depth picked on validation by the full-data cross-entropy arm. The cache holds 13,527 traces and 236,648 steps, so a trace averages about 17.5 steps.

**Scorer** (`src/utils/cp_scorer.py`). Linear projection to width 256 and a LayerNorm, then a bidirectional pre-norm Transformer encoder (2 layers, 4 heads, feed-forward 1,024, GELU, dropout 0.1, rotary position encoding over step positions), then a linear head giving one logit per step. `π` is the softmax of the logits over the steps of the trace.

**Score and evaluation** (`setup/metric/split_cp_cov_ineff_v1.yaml`). The score of step t is `S_t = 1 − π_t`. Evaluation is plain split conformal prediction: the threshold is the `ceil((1 − α)(m + 1))`-th smallest true-step score among the m calibration traces, and the set is every step with a score at or below it. Reported at α = 0.05, 0.1 and 0.2: coverage, and relative set size `|C| / T` (lower is better).

## 3. Algorithm as implemented

This is `train()` in `src/utils/cp_train.py` in its learned-threshold mode (`mode: dpsm` in the config).

```
Inputs:  D1 (training half 1, with labels y = first error step)
         D2 (training half 2, labels unused)
         val; α, lr, weight decay, batch size b, epochs, λ, τ, γ, q0
Model:   scorer f over frozen step embeddings; π = softmax of f(trace) over its steps
         score of step t:  S_t = 1 − π_t

q ← q0
optimiser ← AdamW(lr, weight decay), cosine schedule over all updates
best ← none

for epoch in 1..epochs:
    for each minibatch B1 of D1 (shuffled, without replacement):
        B2 ← b traces drawn from D2 with replacement

        # 1. classification loss on B1
        L_cls  ← mean over B1 of  −log(π_y + ε)

        # 2. soft set-size loss on B2, q held constant (no gradient through q)
        L_size ← mean over B2 of  (1/T) Σ_t sigmoid((π_t − (1 − q)) / τ)

        # 3. one encoder update on the joint loss
        θ ← optimiser step on  L_cls + λ · L_size

        # 4. pinball update of the threshold, using B1's π from before step 3
        miss ← fraction of B1 with  1 − π_y ≥ q
        q ← clip(q − γ · (α − miss), 0, 1)

    # model selection, once per epoch; the learned q is not used here
    split val into two fixed halves; calibrate on one, score the other, both ways
    v ← mean calibrated relative set size at level α
    if v < best.v:  best ← (θ, v, epoch)

restore θ ← best.θ

# Evaluation: plain split conformal, learned q discarded
q̂ ← ceil((1 − α)(m + 1))-th smallest value of {1 − π_y} on the calibration split
C(trace) ← { t : 1 − π_t ≤ q̂ }
report coverage and |C| / T on the test split
```

Properties of this implementation that matter for reading the results:

- **The threshold only sees half 1.** Step 4 estimates `q` from the same traces the classification loss is fitting.
- **The threshold update is asymmetric.** `q` rises by up to `γ(1 − α)` per update (every trace missed) and falls by at most `γα` (no trace missed). At α = 0.1 it can climb nine times faster than it can descend.
- **The set-size loss has no coverage term.** Half 2's labels are never used, so `L_size` only rewards a sharp softmax. Coverage enters solely through `q`.
- **`q` is not differentiated.** The encoder gets no gradient from how its outputs move the threshold.
- **A step is softly in the set when `π_t > 1 − q`.** A low `q` means a high bar and small sets; a `q` near 1 means almost every step is in.
- **The comparison arms are the same loop with pieces removed.** The fixed-threshold arm skips step 4 and keeps `q` constant. Plain cross-entropy skips steps 2 and 4.

## 4. Hyperparameters

Fixed for every run (`scripts/experiments/cp_dpsm/config.yaml`):

| Setting | Value |
| --- | --- |
| α during training and for selection | 0.1 |
| Batch size | 32 (157 updates per epoch on 5,000 traces) |
| Epochs | 50 |
| Optimiser | AdamW, weight decay 0.01, cosine schedule to 0 |
| Initial threshold `q0` | 0.5 |
| Embedding depth | hidden state 32 |

Swept, with the selected value (lowest validation relative set size at α = 0.1, seed 0):

| Hyperparameter | Grid | Selected |
| --- | --- | --- |
| Learning rate | 1e-4, 3e-4, 1e-3 | 3e-4 |
| λ, weight of the set-size loss | 0.1, 0.5, 1, 2, 5 | 1 |
| τ, temperature of the soft set | 0.01, 0.05, 0.1 | 0.05 |
| γ, threshold step size | 0.001, 0.005, 0.01, 0.05 | 0.001 |
| Checkpoint | epochs 0 to 49 | epoch 2 |

The sweep was stopped at 90 of 180 runs: every setting at γ = 0.001 and γ = 0.005 ran, γ = 0.01 and 0.05 never ran, and the 3-seed stage never ran. "Selected" therefore means best of 90 on one seed. The choice barely matters: medians by learning rate, λ, τ and γ all lie between 0.439 and 0.447, and only λ = 5 is visibly worse.

## 5. Results

Test set, 1,000 held-out `actprm` tasks, seed 0, all four arms selected the same way (`assets/experiments/cp_dpsm/partial_results.md` and the method's worklog):

| Arm (seed 0) | Test coverage at α = 0.1 | Test relative set size at α = 0.05 / 0.1 / 0.2 | `processbench` relative set size (recalibrated) at α = 0.05 / 0.1 / 0.2 | Top-1 |
| --- | --- | --- | --- | --- |
| Conformal training, learned threshold (best of 90) | 0.894 | 0.562 / 0.424 / 0.257 | 0.470 / 0.361 / 0.220 | 0.393 |
| Cross-entropy + set-size loss, fixed threshold (best of 129) | 0.904 | 0.583 / 0.439 / 0.262 | 0.457 / 0.365 / 0.225 | 0.384 |
| Cross-entropy, half 1 only | 0.905 | 0.634 / 0.459 / 0.278 | 0.539 / 0.397 / 0.246 | 0.397 |
| Cross-entropy, both halves | 0.899 | 0.531 / 0.393 / 0.242 | 0.421 / 0.330 / 0.222 | 0.419 |

Over 3 seeds the two cross-entropy arms give 0.387 ± 0.016 (both halves) and 0.451 ± 0.012 (half 1 only) at α = 0.1. So the learned-threshold arm is a little below its same-data control on one seed, inside what seed noise and best-of-90 selection could produce, and it does not recover the cost of giving up half the labels.

## 6. The best run's training curves

![Classification loss, set-size loss, threshold and validation set size for the best run](figures/loss_and_q_best_run.png)

Run: learning rate 3e-4, λ = 1, τ = 0.05, γ = 0.001, seed 0. The dotted line is the selected epoch (2). Values at chosen epochs, from `assets/experiments/cp_dpsm/sweep/gamma0.001_lam1_layer32_lr0.0003_tau0.05.json`:

| Epoch | Classification loss (half 1) | Set-size loss (half 2) | Learned `q` | Exact 0.9 quantile on half 1 | Validation relative set size | Validation top-1 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 2.204 | 0.012 | 0.629 | 0.970 | 0.479 | 0.367 |
| 2 (selected) | 1.891 | 0.080 | 0.802 | 0.958 | 0.427 | 0.397 |
| 5 | 1.583 | 0.263 | 0.914 | 0.955 | 0.453 | 0.386 |
| 7 | 1.355 | 0.344 | 0.938 | 0.935 | 0.475 | 0.372 |
| 9 | 1.063 | 0.354 | 0.942 | 0.845 | 0.494 | 0.353 |
| 12 | 0.634 | 0.300 | 0.929 | 0.540 | 0.533 | 0.360 |
| 15 | 0.353 | 0.221 | 0.904 | 0.211 | 0.586 | 0.345 |
| 20 | 0.152 | 0.122 | 0.847 | 0.047 | 0.574 | 0.347 |
| 30 | 0.035 | 0.065 | 0.712 | 0.003 | 0.597 | 0.352 |
| 49 | 0.006 | 0.049 | 0.424 | 0.000 | 0.686 | 0.360 |

All four panels show one thing: the scorer memorises half 1 within about 10 epochs, and the threshold is learned on that same half.

### Top left: classification loss on half 1

It falls from 2.2 to 0.006. With about 17.5 steps per trace, a uniform guess costs about `log(17.5) ≈ 2.9`, and a loss of 0.006 means the true step gets probability above 0.99 on nearly every half-1 trace. Validation top-1 stays near 0.36 throughout, so this is memorisation, not learning.

### Top right: set-size loss on half 2

The loss is the average fraction of steps softly inside the set.

- **Small at the start (0.012).** This is a wrong threshold, not a good model. `q` starts at 0.5, so a step needs probability above 0.5 to enter, while the untrained scorer gives every step roughly 1/T (about 0.06). The sets are almost empty and would cover far less than 90%.
- **Rise to the peak (epochs 0 to 9, up to 0.354).** `q` climbs to 0.94, so the bar for entering drops to about 0.06 and many steps qualify. The peak of the loss coincides with the peak of `q`.
- **Gradual decline (to 0.049).** The softmax becomes sharp, one step taking almost all the mass, so few steps clear the bar. The loss pushes for exactly this on half 2. The final value is a little under one step per trace.

The low final value does not mean good sets. Half 2's labels are never used, so the loss rewards confident sets whether or not they contain the error.

### Bottom right: validation relative set size at 90% coverage

This panel ignores the learned `q`. It recalibrates the threshold on one half of validation and measures set size on the other, so coverage is held at about 0.90 at every epoch and only the set size moves.

The best value is at epoch 2 (0.427), and that is the checkpoint the run restores and reports. After that the curve rises to 0.686. The scorer becomes confident and often wrong on unseen traces, so covering 90% of true error steps requires a threshold that admits steps with near-zero probability, which pulls in most of the trace.

At epoch 2 the learned `q` was 0.80 against a target of 0.96, and the set-size loss was 0.08 against a classification loss of 1.89. The selected model is therefore close to an early-stopped cross-entropy model, and this run hardly tests conformal training.

### Bottom left: the threshold

**The orange line** is the exact 0.9 quantile of the true-step scores on half 1, recomputed from scratch at the end of each epoch:

1. Run the current model on every trace in half 1.
2. For each trace take the score of its true error step, `1 − π_y`. Low means the model gave that step high probability; near 1 means almost none.
3. Sort the 5,000 scores and take the value 90% of the way up.

It answers: with the model as it is now, what threshold would put the true error step inside the set for exactly 90% of half-1 traces? The pinball update never computes this quantile. It nudges `q` up when a batch has more than 10% misses and down when it has fewer, and the point where those nudges balance is this quantile. So the orange line is where the blue line is trying to go, and the gap between them is the lag.

**Shape of the orange line.**

- **Epochs 0 to 7, near 0.97.** The model is weak. On the hardest 10% of traces it gives the true step about 0.03 probability, so covering them needs a threshold near 0.97, which admits nearly every step.
- **Epochs 8 to 20, the collapse.** The model memorises half 1. By epoch 15 the quantile is 0.21, meaning even the 90th-percentile trace has `π_y` of about 0.8.
- **After epoch 25, at 0.** `π_y` is about 1 on essentially every half-1 trace.

**What a near-zero orange line means.** On half 1, one-step sets already give 90% coverage. By itself that could describe a perfect model. Here it describes memorisation, because the same model needs sets covering 69% of the trace to reach 90% coverage on validation. Two consequences follow:

- **The target is uninformative.** The threshold that works on half 1 says nothing about the threshold needed on unseen traces, which by then is close to 1.
- **The set-size loss is trained at the wrong operating point.** As `q` follows the orange line down, the loss asks for sets far tighter than any calibrated threshold will allow at test time.

**Shape of the blue line (the dome).**

- **Fast rise.** While nearly every trace is missed, `q` gains up to γ(1 − α) = 0.0009 per update, or 0.14 per epoch. It goes from 0.5 to 0.63 in the first epoch and meets the target at about epoch 7.
- **Slow, straight fall.** Once no trace is missed, `q` can lose only γα = 0.0001 per update, or 0.016 per epoch. The observed slope is about 0.014 per epoch, and `q` is still 0.42 at epoch 49 while its target is 0.

The dome is a fast rise followed by a rate-limited descent after a target that fell off a cliff. The lag is not the main problem: the target is itself wrong after memorisation.

### What the two lines should look like

- **Orange:** starts near 1, falls as the model learns, then flattens at a value above 0 that reflects what the model can do on unseen traces. No cliff. The real test is that it matches the same quantile computed on held-out traces.
- **Blue:** rises quickly from its start value, meets the orange line within the first epoch or two, then stays on it with a small, smooth lag.
- **Timing:** the two have met and settled before the selected epoch, so the set-size loss acts at the right threshold for most of the training that counts. Here they meet at epoch 7 and the selected epoch is 2.

On this data the plateau would probably be high. At epoch 2, before much memorisation, the half-1 quantile is 0.958 and the best validation sets still hold 43% of the steps.

## 7. Other figures

Copied from `assets/experiments/cp_dpsm/plots/`, drawn by `src/utils/cp_plots.py`. The descriptions are the worklog's; these two have not been analysed in this note.

- `figures/training_curves.png`: the best run of each of the four arms (classification loss, set-size loss, threshold, validation top-1, validation relative set size, validation coverage).
- `figures/threshold_tracking.png`: learned `q` against the exact quantile at γ = 0.001 and γ = 0.005.

Not copied: `all_runs.png` (validation relative set size per epoch for every finished run) and `sweep_sensitivity.png` (best validation relative set size of every run, by setting).

## 8. What this implies

- **Ruling (D002).** Work Package 1 does not go to the synthetic corpus unchanged. The scorer's overfitting and the threshold being estimated on memorised traces are fixed before the loss is judged.
- **A faster threshold alone does not help.** At γ = 0.005, `q` reaches 0.97 within one epoch and the best validation set size is 0.428 against 0.427.
- **Open, from the closing summary:** slowing the overfitting (stronger regularisation, a smaller scorer, or more of the 19,778 reserve tasks); estimating the threshold on held-out traces instead of half 1; γ = 0.01 and 0.05 and a warm start for `q`; the in-batch differentiable-quantile variant, which uses all the data.
- **A cheap diagnostic, not yet built:** log the exact 0.9 quantile on validation each epoch and draw it as a third line in the threshold panel. The epoch where it separates from the half-1 quantile is where the learned threshold stops being trustworthy.

## Sources

- Campaign and ruling: `docs/campaigns/2026-11-28-C002_conformal_training_first_error_proxy/README.md`, `docs/decisions/nodes/D002-conformal-training-first-error-proxy/node.md`.
- Worklogs: `worklogs/cp_dpsm.md` and `worklogs/cp_step_embeddings.md` in the campaign folder.
- Code: `src/utils/cp_train.py`, `src/utils/cp_scorer.py`, `src/utils/cp_eval.py`, `src/utils/cp_plots.py`.
- Config and results: `assets/experiments/cp_dpsm/config.resolved.yaml`, `assets/experiments/cp_dpsm/partial_results.md`, `assets/experiments/cp_dpsm/sweep/`.
- Method specification: `notes/workpackages/wp1.tex`.
