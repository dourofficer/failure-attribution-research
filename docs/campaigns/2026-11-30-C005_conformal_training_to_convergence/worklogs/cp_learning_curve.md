# Worklog: `cp_learning_curve`

## 2026-11-30, run 1 (inside holder allocation, Slurm job 1130964)

```
Run:      Cross-entropy for 200 epochs on nested subsets of 1,000 / 2,000 / 4,000 / 8,000 training traces, for the per-step MLP, the 1-layer Transformer and the linear probe, to see how the calibrated set size moves with the number of traces
Command:  GPUS="1 2" PROCS_PER_GPU=3 bash scripts/experiments/c005_conformal_training_to_convergence/cp_learning_curve/script.sh
Needs:    2 A100 on node02, ~0.2 hours
Writes:   assets/experiments/c005_conformal_training_to_convergence/cp_learning_curve/
Smoke:    passed, 96 traces, 12 runs of 12 epochs, under 1 minute, 1 card
Resume:   yes, skips finished runs
Decides:  None
```

Launched under `Launch: auto` ([RESEARCHER], 2026-11-30). The 10,000-trace point is read from `cp_ce_converged`; the report is rerun once that experiment has finished.

**What was run.** 12 runs of 200 epochs on cards 1 and 2, about 5 minutes. Markers `.ce.done`, `.report.done`, `.done` present; 12 run files, 2 figures. The report was rerun after `cp_ce_converged` finished, to add the 10,000-trace rows.

**Result** (`assets/experiments/c005_conformal_training_to_convergence/cp_learning_curve/results.md`; figures `plots/learning_curve.png`, `plots/training_curves.png`). Test relative set size at α = 0.1, best validation epoch (last epoch in brackets), for 1,000 / 2,000 / 4,000 / 8,000 / 10,000 training traces:

| Scorer | 1,000 | 2,000 | 4,000 | 8,000 | 10,000 |
| --- | --- | --- | --- | --- | --- |
| per-step MLP | 0.550 (0.685) | 0.493 (0.600) | 0.500 (0.588) | 0.455 (0.576) | 0.459 (0.611) |
| 1-layer Transformer | 0.490 (0.761) | 0.473 (0.646) | 0.482 (0.620) | 0.441 (0.589) | 0.450 (0.615) |
| linear probe | 0.530 (0.652) | 0.488 (0.599) | 0.484 (0.561) | 0.458 (0.508) | 0.456 (0.487) |

At α = 0.05 the best-epoch size goes from 0.744 / 0.690 / 0.676 (MLP / Transformer / linear probe) at 1,000 traces to 0.597 / 0.574 / 0.621 at 10,000; at α = 0.2 from 0.328 / 0.318 / 0.327 to 0.264 / 0.297 / 0.284. Test top-1 at the best epoch rises from 0.29 to 0.34 at 1,000 traces to 0.37 to 0.41 at 10,000. The best epoch is between 2 and 18 at every size.

**Insight.** More traces help, but slowly: from 1,000 to 10,000 traces the best-epoch set size at α = 0.1 falls by 0.04 to 0.09, and from 8,000 to 10,000 it does not move (within 0.01, one seed). The curve is not steep enough at 8,000 to 10,000 to expect a large gain from a few times more traces of the same kind. The gap between best and last epoch does not close with more data for the non-linear scorers (0.12 to 0.17 at 8,000 and 10,000), and closes for the linear probe (0.12 at 1,000, 0.03 at 10,000).

**Rules out.** Too few training traces as the main reason the sets are large at 10,000 traces: 5 times more data (2,000 to 10,000) buys about 0.03 at α = 0.1. More data as a cure for the memorisation of the two non-linear scorers within this range.

**For the campaign's question.** The baseline the conformal fine-tunes must beat is not limited by the number of traces in this range, which points at the features or the labels rather than at the amount of data.

## 2026-11-30: Rerun with the settings decided on 2026-11-30

The outputs of the first run were moved to `/export/home3/thanhdo/scratch/c005_superseded/old_settings_2026-11-30/cp_learning_curve/`; the numbers of the entry above refer to that folder. Same changes as the baseline: per-scorer regularisation and the best epoch chosen by validation classification loss.

```
Run:      cross-entropy baseline on 1,000 to 8,000 training traces, three scorers, 200 epochs, per-scorer regularisation
Command:  PROCS_PER_GPU=4 bash scripts/experiments/c005_conformal_training_to_convergence/cp_learning_curve/script.sh
Needs:    4 H100 on node06, ~10 min
Writes:   assets/experiments/c005_conformal_training_to_convergence/cp_learning_curve/
Smoke:    passed, 20 s, 1 H100
Resume:   yes, skips finished runs
Decides:  None
```

Launched 2026-11-30 as part of Slurm job 1131011 (`sbatch -p PH100q -w node06 --gres=gpu:4 -c 32 --mem=64G -t 12:00:00 /export/home3/thanhdo/scratch/c005_logs/c005_chain.sh`), which runs the baseline, the learning curve, the grid from the last-epoch start and the grid from the best start one after another with `PROCS_PER_GPU=4`; log `/export/home3/thanhdo/scratch/c005_logs/c005_chain-1131011.out`.

### Result (2026-11-30, job 1131011, finished)

What was run: the card above, on 4 H100 of node06, in about 3 minutes. Artifacts checked: 12 runs (3 scorers × 4 subset sizes) with `.ce.done`, `.report.done`, `.done`; `assets/experiments/c005_conformal_training_to_convergence/cp_learning_curve/results.md`, `results.json`, `plots/learning_curve.png`, `plots/training_curves.png`. The 10,000-trace rows come from the rerun baseline.

Test relative set size at α = 0.1, best (lowest validation loss) with the last epoch in brackets, for 1,000 / 2,000 / 4,000 / 8,000 / 10,000 training traces, one seed:

- per-step MLP: 0.512 (0.561), 0.473 (0.552), 0.458 (0.540), 0.441 (0.508), 0.443 (0.466)
- 1-layer Transformer: 0.503 (0.652), 0.485 (0.598), 0.475 (0.589), 0.433 (0.498), 0.419 (0.486)
- linear probe: 0.525 (0.652), 0.499 (0.599), 0.479 (0.561), 0.462 (0.508), 0.479 (0.487)

Top-1 at the best epoch rises from 0.29 to 0.35 at 1,000 traces to 0.37 to 0.41 at 8,000 to 10,000.

**Insight.** Sets shrink with more training traces for every scorer and the curve has not flattened for the Transformer (0.433 → 0.419 from 8,000 to 10,000); the MLP is flat over that last step (0.441 → 0.443), which is inside the one-seed spread seen before (about 0.01). The gap between best and last epoch shrinks as data grows (Transformer 0.149 at 1,000, 0.067 at 10,000), which is what overfitting predicts.

**Rules out.** Nothing about set-size losses. It rules out reading the 10,000-trace baseline as data-saturated for the Transformer.

**For the campaign's question.** More traces remain a direct route to smaller sets, independent of the set-size loss; the grid's gains should be compared with the roughly 0.02 to 0.04 that doubling the data buys.

## 2026-12-01: Rerun with input dropout 0.3 for the per-step MLP

[RESEARCHER], 2026-12-01: the per-step MLP's input dropout goes from 0.5 to 0.3, so that its training loss ends lower; the 1-layer Transformer (weight decay 0.5, input dropout 0.3) and the linear probe are unchanged. The outputs of the entry above were moved to `/export/home3/thanhdo/scratch/c005_superseded/mlp_indrop0.5_2026-12-01/cp_learning_curve/`.

```
Run:      cross-entropy baseline, 1,000 to 8,000 training traces, three scorers, 200 epochs; per-step MLP with input dropout 0.3
Command:  PROCS_PER_GPU=4 bash scripts/experiments/c005_conformal_training_to_convergence/cp_learning_curve/script.sh
Needs:    3 H100 on node06, ~5 min
Writes:   assets/experiments/c005_conformal_training_to_convergence/cp_learning_curve/
Smoke:    passed on 2026-11-30 with the same code (only the dropout value changed)
Resume:   yes, skips finished runs
Decides:  None
```

Launched 2026-12-01 in Slurm job 1131023 (baseline, then learning curve; `/export/home3/thanhdo/scratch/c005_logs/c005_baseline2.sh`).

### Stopped by [RESEARCHER] (2026-12-01)

Job 1131023 was cancelled after 5 minutes, during this experiment's training. The output folder is partial (no `.done`, no report); no number from it is used. A rerun skips the runs already finished.

## 2026-12-01: Stopped, experiment dropped

Stopped: the rerun with the final settings (MLP input dropout 0.3) was stopped by [RESEARCHER] and is partial; the campaign was closed on 2026-12-01 without finishing it. The earlier complete run above used superseded settings. **Rules out.** Nothing new. **For the campaign's question.** The learning curve is repeated in C006 on PRM800K if [RESEARCHER] keeps it.
