# Worklog: cp_pca_inputs

## 2026-11-29: full run queued (Slurm job 1130274, after 1130273)

```
Run:      Fit whitened PCA on the steps of the 10,000 training traces, per backbone and depth, and write 256 components for every split
Command:  sbatch -p RTXA6Kq --gres=gpu:1 -c 8 -J pca --dependency=afterok:1130273 -o assets/experiments/c003_conformal_training_reduced_scorer/cp_pca_inputs/logs/slurm-%j.out --wrap "bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_pca_inputs/script.sh"
Needs:    1 card, ~15 minutes, after the embedding run
Writes:   assets/experiments/c003_conformal_training_reduced_scorer/cp_pca_inputs/{pca,manifest.json}, ~1 GB
Smoke:    passed, 96 traces, 8 files at 256 components, 0.2 minutes, 1 card
Resume:   yes, skips (backbone, depth) pairs on disk
Decides:  None (verify must pass: training-step covariance within 0.02 of the identity; reports variance kept at 64/128/256)
```

- **What was run:** "go" from [RESEARCHER] on 2026-11-29. Job 1130274 is held on the embedding job finishing without error.
- **Smoke findings:** fitted on 556 training steps; covariance of the fitting rows within 0.0002 of the identity after float16 rounding. The variance kept in smoke (95 to 99% at 256) is inflated by the small sample and is not a result.
- **Result:** pending.

## 2026-11-29: re-queued as Slurm job 1130276

- Job 1130274 was cancelled while pending: it was held on the first embedding job ending without error, which cannot happen (see the embedding worklog). Job 1130276 is the same command, held on the embedding rerun 1130275.

## 2026-11-29: result (job 1130276)

- **What was run:** job 1130276, 1.7 minutes on 1 card, after the embedding rerun finished.
- **Result:** `assets/experiments/c003_conformal_training_reduced_scorer/cp_pca_inputs/pca` (8 files of 256 whitened components, 1.1 GB) and `manifest.json`. Each fit used the 192,024 steps of the 10,000 training traces. Verification passed: the same 13,527 traces in every file, covariance of the fitting rows within 0.00005 of the identity (bar 0.02). Share of training variance kept:

| Backbone | Layer | 64 | 128 | 256 |
| --- | --- | --- | --- | --- |
| Qwen3.5-9B | 8 | 0.696 | 0.773 | 0.842 |
| Qwen3.5-9B | 16 | 0.678 | 0.753 | 0.820 |
| Qwen3.5-9B | 24 | 0.662 | 0.747 | 0.824 |
| Qwen3.5-9B | 32 | 0.701 | 0.773 | 0.841 |
| Qwen3-Embedding-8B | 9 | 0.723 | 0.801 | 0.867 |
| Qwen3-Embedding-8B | 18 | 0.923 | 0.943 | 0.960 |
| Qwen3-Embedding-8B | 27 | 0.703 | 0.778 | 0.845 |
| Qwen3-Embedding-8B | 36 | 0.697 | 0.781 | 0.851 |

- **Insight:** 256 components keep 82 to 87% of the variance everywhere except Qwen3-Embedding-8B at layer 18, where 64 components already keep 92%: a few directions dominate that layer. Whitening rescales them to unit variance, so this says nothing yet about which layer is useful.
- **What it rules out:** leakage of validation, calibration, test or external steps into the fit (fit rows are counted against the training splits), and a 256-component input that would discard most of the variance.
- **For the campaign's question:** nothing yet; 15 to 18% of the variance is outside the reduced inputs, which the raw-embedding reference row of the cross-entropy selection will price.
