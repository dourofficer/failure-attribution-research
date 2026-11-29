# cp_pca_inputs

**Campaign:** `docs/campaigns/2026-11-29-C003_conformal_training_reduced_scorer/` (node D003)

## What it does

Reduces the frozen step embeddings of both backbones (Qwen3.5-9B and Qwen3-Embedding-8B, width 4,096) to 256 whitened principal components per backbone and depth. PCA is fitted on the steps of the 10,000 training traces only; validation, calibration, test and ProcessBench steps are projected with the fitted mean and components and never enter the fit.

## Setup

Named in `scripts/experiments/c003_conformal_training_reduced_scorer/cp_pca_inputs/config.yaml`. It reads two embedding caches: the C002 Qwen3.5-9B cache and the C003 Qwen3-Embedding-8B cache. The second one names the traces and carries the 8,000 / 2,000 split labels; the first is matched to it by trace id, with lengths and labels checked.

## Stages

1. **build** (`build.py`, `pca.py`): per backbone and depth, the covariance of the training steps in float64 from one streamed pass, its top 256 eigenvectors, then the whitened scores of every step. Uses a GPU when one is visible. A pair already on disk is skipped.
2. **verify** (`verify.py`): same traces in every file, row counts, finite values, the fitting-step count, and the covariance of the fitting rows against the identity; writes `manifest.json` with the share of variance kept at 64, 128 and 256 components.

```bash
SMOKE=1 srun -p RTXA6Kq --gres=gpu:1 -c 8 bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_pca_inputs/script.sh   # reads the smoke embedding cache
sbatch -p RTXA6Kq --gres=gpu:1 -c 8 -J pca -o assets/experiments/c003_conformal_training_reduced_scorer/cp_pca_inputs/logs/slurm-%j.out \
  --wrap "bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_pca_inputs/script.sh"
bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_pca_inputs/status.sh
uv run pytest src/experiments/c003_conformal_training_reduced_scorer/cp_pca_inputs -q
```

Outputs go to `assets/experiments/c003_conformal_training_reduced_scorer/cp_pca_inputs/pca/`: `<backbone>_L<depth>.npz` (`ids`, `dataset`, `split`, `lengths`, `y`, and `emb` with 256 float16 columns, steps of all traces concatenated in order) and `<backbone>_L<depth>.pca.npz` (mean, components, eigenvalues). Whitened components are nested, so the 64 and 128-dimension inputs are the first 64 and 128 columns of `emb`; no separate files are written for them.
