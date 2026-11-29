# The soft set-size loss on softmax step scores: what a working run looks like, what we saw, and why

Written 2026-11-29 after campaign C003 (decision node D003, not yet closed). It records how the step scores are built, what the training curves would look like if conformal training worked against what they looked like, why the set-size loss had no grip, a check to run before the next sweep, and smaller practical notes. Every number comes from the saved runs of C003 and is recomputed by the script in section 7. Companion note: `conformal_training_first_error.md` (campaign C002: setting, algorithm, how to read the curves).

## 1. In one paragraph

In C003 both conformal-training arms matched plain cross-entropy on both backbones: relative set size on test at α = 0.1 was 0.469 (learned threshold) and 0.464 (in-batch quantile) against 0.452 for the baseline on Qwen3.5-9B, and 0.563 and 0.557 against 0.541 on Qwen3-Embedding-8B. Unlike C002, the threshold tracked its quantile, so a lagging threshold is not the cause. The cause visible in the saved outputs is that the soft set size, at temperatures 0.05 and 0.1, does not measure set size on these scores: 81% of all steps lie within 0.05 of the threshold, so the sigmoid is close to 0.5 for almost every step, and a model whose real sets are 13% smaller gets the same soft set size. The loss had almost nothing to optimise. The same soft set size computed on log-probabilities tracks the real one within 0.02 and orders the models correctly; whether training on it helps is untested.

## 2. How the step scores are built

The scorer outputs one logit per step. A softmax over the steps of one trace (padding masked out) gives probabilities `π_t` that sum to 1, and the nonconformity score of step `t` is `s_t = 1 − π_t`. A step is in the prediction set when `s_t ≤ q`, where `q` is the threshold from split conformal calibration.

Three consequences that are easy to get backwards:

- **Lower score means more suspect.** A step is kept when its score is below the threshold, which is the same as `π_t ≥ 1 − q`.
- **Scores do not sum to 1.** In a trace of `T` steps they sum to `T − 1`. Only the probabilities sum to 1.
- **A threshold of 0.985 is a probability floor of 1.5%.** Many steps can clear it at once.

### A real trace

Qwen3.5-9B, learned-threshold arm, seed 0, test trace 59: 19 steps, true first-error step 16, calibrated threshold 0.9851 at α = 0.1, so a step is kept when `π_t ≥ 0.0149`.

| Step | Probability `π_t` | Score `1 − π_t` | In the set |
| --- | --- | --- | --- |
| 0 | 0.0033 | 0.9967 | no |
| 1 | 0.0007 | 0.9993 | no |
| 2 | 0.0013 | 0.9987 | no |
| 3 | 0.0116 | 0.9884 | no |
| 4 | 0.0130 | 0.9870 | no |
| 5 | 0.0186 | 0.9814 | yes |
| 6 | 0.0104 | 0.9896 | no |
| 7 | 0.0169 | 0.9831 | yes |
| 8 | 0.0016 | 0.9984 | no |
| 9 | 0.0013 | 0.9987 | no |
| 10 | 0.0601 | 0.9399 | yes |
| 11 | 0.0356 | 0.9644 | yes |
| 12 | 0.0157 | 0.9843 | yes |
| 13 | 0.1810 | 0.8190 | yes |
| 14 | 0.0607 | 0.9393 | yes |
| 15 | 0.0135 | 0.9865 | no |
| **16 (true error)** | 0.1961 | 0.8039 | yes |
| 17 | 0.3559 | 0.6441 | yes |
| 18 | 0.0028 | 0.9972 | no |

The probabilities sum to 1.000 and the scores to 18.000. The set has 9 of 19 steps.

- **The set is "every step not ruled out".** Steps 5, 7 and 12 are in with probabilities of 1.6 to 1.9%; steps 4 and 15 are out at 1.3%. The cut falls in a crowded region, so a small change in a score flips membership.
- **The top pick is wrong.** Step 17 gets 0.36, the true step 16 gets 0.20 and step 13 gets 0.18. The scorer has found a neighbourhood, not a step.
- **Three steps hold 73% of the mass, yet the set needs nine.** The threshold is set by the hardest 10% of traces, where the true step gets about 1.5%, and it applies to every trace.

### Range of the scores

Learned-threshold arm, test split, 3 seeds pooled:

| Quantity | Backbone | Min | 5% | 25% | Median | 75% | 95% | Max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Score of every step | Qwen3.5-9B | 0.038 | 0.736 | 0.957 | 0.988 | 0.997 | 0.9995 | 1.000 |
| Score of every step | Qwen3-Embedding-8B | 0.038 | 0.738 | 0.956 | 0.987 | 0.996 | 0.9995 | 1.000 |
| Score of the true error step | Qwen3.5-9B | 0.038 | 0.276 | 0.608 | 0.832 | 0.953 | 0.993 | 0.999 |
| Score of the true error step | Qwen3-Embedding-8B | 0.038 | 0.347 | 0.717 | 0.899 | 0.969 | 0.995 | 1.000 |
| Lowest score in a trace | Qwen3.5-9B | 0.038 | 0.243 | 0.461 | 0.598 | 0.710 | 0.814 | 0.911 |
| Lowest score in a trace | Qwen3-Embedding-8B | 0.038 | 0.249 | 0.492 | 0.622 | 0.722 | 0.814 | 0.919 |

Half of all steps score above 0.988, because about 19 probabilities share a total of 1. To cover 90% of true error steps the threshold has to reach the 90th percentile of the "true error step" row, which is 0.98 to 0.99 and lies inside that compressed band. There, a shift of 0.01 in the threshold moves the set by about 2 steps.

### Steps kept per trace

Learned-threshold arm, test split (traces average 19.3 steps), mean over 3 seeds, target coverage 0.9:

| Backbone | Threshold used | Threshold | Steps kept per trace | Share of the trace | Coverage |
| --- | --- | --- | --- | --- | --- |
| Qwen3.5-9B | Learned in training | 0.976 | 6.84 ± 0.11 | 0.374 | 0.836 |
| Qwen3.5-9B | Recalibrated on the calibration split | 0.985 | 8.62 ± 0.05 | 0.469 | 0.889 |
| Qwen3-Embedding-8B | Learned in training | 0.985 | 9.14 ± 0.77 | 0.496 | 0.857 |
| Qwen3-Embedding-8B | Recalibrated on the calibration split | 0.989 | 10.40 ± 0.10 | 0.563 | 0.892 |

No trace gets an empty set under either threshold.

## 3. What the curves would look like if it worked, against what we saw

Each run figure has six panels over optimiser steps, with a dotted line at the selected epoch (counted from 0). The three figures below are the selected sweep runs of Qwen3.5-9B, seed 0.

![Cross-entropy baseline, selected run](figures/c003_run_cross_entropy_qwen3_5_9b.png)

![Learned threshold, selected run](figures/c003_run_learned_threshold_qwen3_5_9b.png)

![In-batch quantile, selected run](figures/c003_run_inbatch_quantile_qwen3_5_9b.png)

| Panel | If conformal training helped | What we saw (learned threshold; the in-batch arm is the same) |
| --- | --- | --- |
| Set-size loss on training batches | Falls steadily, for example from 0.55 to 0.35, and keeps falling after the classification loss has flattened | 0.558 at epoch 2, 0.531 at epoch 19: a fall of 0.03 in 18 epochs |
| Validation relative set size | Ends below the baseline's curve by more than the seed spread (0.006 on test) and keeps improving late in training | Minimum 0.454 at epoch 9, then 0.473 to 0.476; the baseline's minimum is 0.444 at epoch 8 |
| Threshold and exact 0.9 quantile | Both drift down together, for example from 0.98 towards 0.93, because the true error step gets more probability | Both stay between 0.970 and 0.982 for the whole run |
| Validation top-1 and coverage | Coverage stays at 0.9; top-1 flat or slightly lower, since the gain should come from fewer low-probability steps passing the cut | Coverage 0.9; top-1 0.36, the same as the baseline |
| Classification loss | Much as in the baseline, perhaps a little slower | 1.75 at epoch 19 against 1.62 for the baseline |
| Gradient norms | The set-size gradient stays a visible fraction of the classification gradient | It does: about 8% of it at weight 1 (ratio 13) |

Values behind the table, at chosen epochs:

| Arm | Epoch | Classification loss | Set-size loss | Threshold | Exact 0.9 quantile | Validation relative set size | Validation top-1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cross-entropy baseline | 0 | 2.347 | 0.598 (measured only) | | 0.979 | 0.521 | 0.323 |
| Cross-entropy baseline | 5 | 1.971 | 0.505 (measured only) | | 0.973 | 0.459 | 0.375 |
| Cross-entropy baseline | 8 (selected) | 1.836 | 0.490 (measured only) | | 0.969 | 0.444 | 0.376 |
| Cross-entropy baseline | 19 | 1.617 | 0.504 (measured only) | | 0.958 | 0.448 | 0.355 |
| Learned threshold | 0 | 2.474 | 0.416 | 0.982 | 0.982 | 0.539 | 0.309 |
| Learned threshold | 5 | 2.022 | 0.552 | 0.976 | 0.976 | 0.488 | 0.345 |
| Learned threshold | 9 (selected) | 1.893 | 0.543 | 0.977 | 0.973 | 0.454 | 0.357 |
| Learned threshold | 19 | 1.749 | 0.531 | 0.975 | 0.970 | 0.476 | 0.359 |
| In-batch quantile | 0 | 2.522 | 0.596 | 0.972 | 0.980 | 0.577 | 0.288 |
| In-batch quantile | 5 | 2.129 | 0.566 | 0.974 | 0.974 | 0.489 | 0.347 |
| In-batch quantile | 12 (selected) | 1.999 | 0.549 | 0.972 | 0.972 | 0.465 | 0.358 |
| In-batch quantile | 19 | 1.959 | 0.543 | 0.971 | 0.970 | 0.473 | 0.367 |

The learned-threshold arm's set-size loss at epoch 0 (0.416) is low only because the threshold starts at 0.5 and takes about 25 steps to reach 0.98.

The baseline's set-size loss is measured at temperature 0.05 on the training batch and never trained on. It falls from 0.60 to 0.50, which is more than the trained loss falls in either conformal arm (0.56 to 0.53 and 0.60 to 0.54). The two are not measured on the same traces (the baseline's is on traces it also fits with cross-entropy, the learned-threshold arm's is on the separate 2,000 tasks), so this is not a clean comparison, but it shows that training on the loss did not move it further than cross-entropy alone does.

### How to read a run

- **The set-size loss falls and validation set size follows it down:** the loss does something cross-entropy does not, and it transfers. This is the working case.
- **The set-size loss falls and validation does not follow:** the scorer shrinks sets on training traces only. Look at regularisation or data.
- **The set-size loss is flat:** the term has no grip. This is what C003 shows. Raising its weight made validation worse (0.454, 0.465, 0.495 at weights 1, 3, 10 on Qwen3.5-9B) without moving the loss.

## 4. Why the loss was flat

The loss replaces the indicator "step `t` is in the set" with `sigmoid((q − s_t) / τ)` and averages it over the steps of a trace. That approximates the indicator only when scores are spread over many temperatures around the threshold. Here the threshold is about 0.98 and scores cannot exceed 1, so the whole region above the threshold is 0.02 wide, less than half of the smaller temperature (0.05).

Measured on the test split at α = 0.1, mean over 3 seeds:

| Backbone | Model | Real relative set size | Soft size, τ = 0.1 | Soft size, τ = 0.05 | Soft size, τ = 0.01 | Soft size on log-probabilities, τ = 0.5 | Steps within 0.05 of the threshold |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-9B | Cross-entropy baseline | 0.452 | 0.557 | 0.573 | 0.539 | 0.456 | 0.81 |
| Qwen3.5-9B | Learned threshold | 0.469 | 0.559 | 0.577 | 0.556 | 0.472 | 0.82 |
| Qwen3.5-9B | In-batch quantile | 0.464 | 0.551 | 0.565 | 0.524 | 0.463 | 0.82 |
| Qwen3.5-9B | Raw 4,096-wide reference | 0.392 | 0.554 | 0.565 | 0.527 | 0.396 | 0.84 |
| Qwen3-Embedding-8B | Cross-entropy baseline | 0.541 | 0.567 | 0.594 | 0.598 | 0.529 | 0.78 |
| Qwen3-Embedding-8B | Learned threshold | 0.563 | 0.572 | 0.601 | 0.635 | 0.559 | 0.80 |
| Qwen3-Embedding-8B | In-batch quantile | 0.557 | 0.560 | 0.588 | 0.593 | 0.537 | 0.79 |
| Qwen3-Embedding-8B | Raw 4,096-wide reference | 0.483 | 0.559 | 0.578 | 0.555 | 0.479 | 0.81 |

- **The soft size does not see real differences.** The raw-embedding model has sets 13% smaller than the baseline on Qwen3.5-9B (0.392 against 0.452); at τ = 0.05 its soft size is 0.565 against 0.573. Across the four models the real size spans 0.39 to 0.47 and the soft size 0.565 to 0.577.
- **About 80% of steps sit within one temperature of the threshold,** where the sigmoid is between 0.27 and 0.73 whatever the scorer does.
- **Most of the gradient cancels.** Where the sigmoid is close to linear, the loss of a trace is a constant plus a multiple of the sum of its scores. With a softmax that sum is always `T − 1`, so moving probability between steps in that region changes nothing. Only the curvature of the sigmoid, and the steps far below the threshold, give a gradient. This is an argument, not a measurement; the table above is the measurement.
- **A smaller temperature does not fix it.** At τ = 0.01 the soft size is still 0.52 to 0.64 and does not order the models as the real size does.
- **Log-probabilities do.** With `sigmoid((log π_t − log(1 − q)) / τ)` at τ = 0.5 the soft size is within 0.02 of the real one for all eight models (within 0.005 for six of them) and orders them the same way on each backbone. The set it describes is the same set, because the logarithm is monotone, so evaluation and the coverage guarantee do not change. No model has been trained on this loss yet: that it tracks set size is measured, that it shrinks sets is not.

## 5. A check to run before any conformal-training sweep

It needs one trained scorer (a cross-entropy run is enough) and takes seconds.

1. On held-out traces, calibrate the threshold at the target α, then compute the real relative set size and the soft set size the loss would use.
2. If they differ by more than about 0.03, the surrogate is not measuring set size at that temperature and score scale.
3. Compute both for two models whose real set sizes differ (for example two inputs or two backbones). If the soft size does not order them the same way, do not train on it.
4. Compute the share of steps within one temperature of the threshold. Above roughly one half, the temperature is too large for the scale of the scores near the cut.
5. After changing the surrogate, re-measure the gradient-norm ratio of the two losses before choosing set-size weights; a ratio measured on the old surrogate describes a different loss.

On the C003 scores, checks 2, 3 and 4 all fail at τ = 0.05 and 0.1, and all pass for the log-probability form at τ = 0.5.

## 6. Smaller practical notes

- **Every training run used α = 0.1.** The learned threshold targets the 0.9 quantile, the in-batch quantile is taken at 0.9, and checkpoints and settings are selected at α = 0.1. The α = 0.05 and 0.2 rows in the results are the same models recalibrated, so at α = 0.2 the conformal arms are evaluated at a level they were not trained for.
- **The training threshold under-covers on held-out traces.** It matches the 0.9 quantile on training traces (gap at most 0.005 in all 12 final runs) but gives 0.84 to 0.86 coverage on test, because the scorer is more confident on traces it trained on. It has to be discarded and recalibrated, which costs 1.3 to 1.8 steps per trace.
- **The two conformal arms need different weight scales.** At weight 1 the set-size gradient is about 8% of the classification gradient in the learned-threshold arm (median norms 0.11 and 1.40) and about equal to it in the in-batch arm (1.46 and 1.44), because the gradient also flows through the in-batch quantile. The weights 1, 3 and 10 came from the baseline's ratio of about 10 and were set-size dominated for the in-batch arm; it was never run with a weak set-size term.
- **The gradient-norm ratio at initialisation is not usable.** It is 29 to 191 at the first step and 6 to 20 from the first epoch on, because the set-size gradient is near zero while the scores are still flat.
- **Reducing the input costs set size.** Raw 4,096-wide embeddings give 0.392 against 0.452 (Qwen3.5-9B) and 0.483 against 0.541 (Qwen3-Embedding-8B); PCA to 256 dimensions is no better than 64 or 128.
- **Cross-step context adds little.** The Transformer beats a per-step MLP by 0.03 on Qwen3.5-9B and not at all on Qwen3-Embedding-8B.
- **The scorer still peaks early.** With weight decay 0.1, dropout 0.3 and encoder width 64, five of six baseline runs select epoch 5 to 9 of 20.
- **Cluster:** the cards take one process each; `/tmp` is node-local, so anything a job reads must be under the shared home.

## 7. Reproducing the numbers

```bash
PYTHONPATH=. uv run python notes/implementation/scripts/set_size_loss_diagnosis.py
```

It reads the final and selected sweep runs under `assets/experiments/c003_conformal_training_reduced_scorer/` and prints the score ranges, the example trace, the steps kept per trace, the soft against real set sizes, and the curve values and gradient norms of section 3.

## Sources

- Campaign: `docs/campaigns/2026-11-29-C003_conformal_training_reduced_scorer/` (README and the five worklogs).
- Results: `results.md` under `cp_ce_select`, `cp_dpsm_8to2` and `cp_inbatch_quantile` in `assets/experiments/c003_conformal_training_reduced_scorer/`, and `cp_ce_select/grad_ratio.json`.
- Code: `src/utils/cp_train.py` (losses, threshold step, in-batch quantile), `src/utils/cp_eval.py` (scores, calibration), `src/utils/cp_step_plots.py` (the run figure).
- Figures: copied on 2026-11-29 from `plots/run_qwen3_5_9b.png` of the three experiments.
