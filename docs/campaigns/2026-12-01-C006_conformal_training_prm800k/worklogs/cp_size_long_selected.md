# Worklog: cp_size_long_selected

## 2026-12-01: launch (job 1131137)

```
Run:      The 24 set-size fine-tunes selected for the report (in-batch quantile and learned threshold, probability and log-probability loss, MLP and Transformer, α 0.05 / 0.1 / 0.2, each at its selected weight and temperature) and the 6 cross-entropy controls, rerun for 300 epochs instead of 150, to see whether a longer set-size stage changes the reported set sizes
Command:  sbatch -p PH100q -w node06 --gres=gpu:4 -c 32 --mem=128G -t 04:00:00 -J c006_size_long --wrap "PROCS_PER_GPU=4 bash scripts/experiments/c006_conformal_training_prm800k/cp_size_long_selected/script.sh"
Needs:    4 H100 (node06), ~0.75 hours
Writes:   assets/experiments/c006_conformal_training_prm800k/cp_size_long_selected/
Smoke:    passed, 30 runs of 12 epochs on the 70-trace cache, 1 minute, CPU (login node)
Resume:   yes, skips finished runs
Decides:  None (no kill bar); read against the 150-epoch counterparts in cp_size_weight_grid/from_best
```

**Setup.** Identical to the 150-epoch runs of `cp_size_weight_grid` started from the best cross-entropy epoch, except `epochs: 300` and `lr_milestones: [150, 225]` (the step decay stays at 50% and 75% of the run). A test checks that every other hyperparameter equals the one saved with the matching 150-epoch run. Requested by [RESEARCHER] on 2026-12-01 ("the same training config but just training for longer"); moving the decay with the run length is my reading, reported to [RESEARCHER] at launch. The weights and temperatures are those selected at 150 epochs and are not reselected.

## 2026-12-01: result (job 1131137 completed)

**What was run.** All 30 runs (24 fine-tunes, 6 controls) for 300 epochs on 4 H100, 16 processes; `.done` present, 30 of 30 run files, report written.

**Result.** `assets/experiments/c006_conformal_training_prm800k/cp_size_long_selected/results.md` (and `results.json`, `plots/`). Test relative set size, one seed.

- At the selected epoch (lowest validation set-size loss), 21 of 24 fine-tunes give exactly the 150-epoch numbers: their selected epoch lies before epoch 75, where the two learning-rate schedules are identical, so the runs coincide up to there.
- Three fine-tunes change. Per-step MLP, in-batch quantile, log-probability loss, α = 0.2: 0.246 (epoch 104) → 0.249 (epoch 78). 1-layer Transformer, in-batch quantile, probability loss τ 0.1, α = 0.05: 0.520 (epoch 7) → 0.584 (epoch 244). Per-step MLP, learned threshold, probability loss τ 0.1, α = 0.05: 0.530 (epoch 12) → 0.630 (epoch 296). In the last two the validation set-size loss on probabilities reaches its minimum late in the run although the real validation set size is larger there.
- At the last epoch the sets are larger after 300 epochs than after 150 in 23 of 24 fine-tunes, by 0.005 to 0.057; the exception is the MLP with the in-batch quantile and the log-probability loss at α = 0.2 (0.247 both).
- The cross-entropy controls at the last epoch also grow: MLP 0.568 → 0.625, 0.423 → 0.469, 0.271 → 0.303 and Transformer 0.586 → 0.594, 0.426 → 0.449, 0.273 → 0.288 at α = 0.05, 0.1, 0.2.
- The log-probability loss with the in-batch quantile still ends below the control at the last epoch (MLP 0.540 / 0.411 / 0.247 against 0.625 / 0.469 / 0.303; Transformer 0.544 / 0.420 / 0.283 against 0.594 / 0.449 / 0.288).
- At the selected epoch and at the last epoch, no fine-tune beats the best 150-epoch numbers; the smallest sets remain 0.515 / 0.374 / 0.241 (Transformer) against the cross-entropy baseline 0.523 / 0.381 / 0.245.

**Insight.** A longer set-size stage does not give smaller sets. The selected epochs are the first 2 to 78 in 22 of 24 runs; the extra epochs at the full learning rate only add overfitting, for the set-size losses as for cross-entropy. The selection rule on the probability loss at τ 0.1 is unreliable over a long run, because that loss does not track the real set size.

**Rules out.** Training length of the set-size stage (150 against 300 epochs, decay at 50% and 75%) as the reason the set-size losses do not beat early-stopped cross-entropy, for the selected weights and temperatures. It does not rule out that another weight or temperature would win at 300 epochs: these were not reselected.

**Meaning for the question.** Unchanged: at most 0.009 below early-stopped cross-entropy, and the in-batch quantile loss limits overfitting relative to cross-entropy trained equally long. The report `notes/reports/2026-12-01-conformal-training-prm800k/report.pdf` now uses these 300-epoch runs.
