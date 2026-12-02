# cp_cosine_decay

## 2026-12-01: Cosine decay over 500 epochs

[RESEARCHER], 2026-12-01: apply a cosine schedule with input dropout 0.3 and 500 epochs. The 200-epoch cosine runs of `cp_regularisation` did not meet the 1% rule (1.29% for the MLP, 5.37% for the Transformer); at 500 epochs the last 10% of training is 50 epochs at less than 2.5% of the peak rate.

```
Run:      cross-entropy from scratch, 500 epochs, per-step MLP (input dropout 0.3) and 1-layer Transformer (weight decay 0.5, input dropout 0.3), 2 warm-up epochs then cosine decay of the learning rate from 1e-3 to zero
Command:  PROCS_PER_GPU=2 bash scripts/experiments/c005_conformal_training_to_convergence/cp_cosine_decay/script.sh
Needs:    1 H100 on node06, ~6 min (Slurm job 1131029, which runs the smoke first)
Writes:   assets/experiments/c005_conformal_training_to_convergence/cp_cosine_decay/
Smoke:    run in the same job before the real run; the real run starts only if it passes
Resume:   yes, skips finished runs
Decides:  pass if the training loss changes by less than 1% over the last 10% of epochs and validation top-1 does not drift at the end; compared with cp_step_decay to choose the schedule of the reruns
```

### Result (2026-12-01, job 1131029, finished)

What was run: the card above, after a passing smoke in the same job; 5 minutes on 1 H100. Artifacts checked: `.ce.done`, `.report.done`, `.done`, two runs of 500 epochs with `schedule: cosine`; `assets/experiments/c005_conformal_training_to_convergence/cp_cosine_decay/results.md`, `results.json`, `plots/`.

| Scorer | Training loss, epochs 401–450 → 451–500 | Change, last 10% | 1% rule | Training loss, epochs 451–475 → 476–500 | Validation top-1, epochs 351–400 / 401–450 / 451–500 | Validation loss, same windows | Validation set size α = 0.1, same windows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP | 0.342 → 0.329 | −0.0132 (3.86%) | not met | 0.331 → 0.326 | 0.354 / 0.359 / 0.360 | 3.88 / 4.00 / 4.05 | 0.529 / 0.529 / 0.529 |
| 1-layer Transformer | 0.335 → 0.292 | −0.0430 (12.85%) | not met | 0.296 → 0.288 | 0.377 / 0.377 / 0.378 | 3.36 / 3.54 / 3.65 | 0.478 / 0.480 / 0.488 |

Test relative set size, best (lowest validation loss, epochs 10 and 7) against last, at α = 0.05 / 0.1 / 0.2: per-step MLP 0.562 / 0.426 / 0.275 against 0.635 / 0.535 / 0.379; 1-layer Transformer 0.533 / 0.419 / 0.255 against 0.621 / 0.489 / 0.328. Top-1 best / last: 0.400 / 0.367 and 0.407 / 0.374.

**Insight.** Cosine decay over 500 epochs does not meet the 1% rule: the rate is still above 1e-4 until about epoch 400, so the model keeps fitting the training traces through most of the run and ends at a much lower training loss (0.33 and 0.29, against 0.70 and 0.52 with step decay at 200 epochs) and a higher validation loss (4.05 and 3.65 against 3.05 and 3.02). Validation top-1 and set size are flat over the last 100 epochs. The last checkpoint is no better than with step decay (top-1 0.367 and 0.374 against 0.374 and 0.390).

**Rules out.** Cosine decay to zero, at 200 or 500 epochs, as a way to meet the 1% rule on the training loss with input dropout 0.3; a longer cosine run as a way to a better last checkpoint.

**For the campaign's question.** Of the schedules tried, only step decay with a held final rate gives a flat training loss (MLP 0.21%, Transformer 1.38%); it is the candidate for the reruns, pending [RESEARCHER].
