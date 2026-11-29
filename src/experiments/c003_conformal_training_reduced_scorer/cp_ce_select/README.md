# cp_ce_select

**Campaign:** `docs/campaigns/2026-11-29-C003_conformal_training_reduced_scorer/` (node D003)

## What it does

For each backbone (Qwen3.5-9B, Qwen3-Embedding-8B) it trains the step scorer with cross-entropy only, on all 10,000 training tasks at batch 128, over every depth (4), reduced input (PCA 64, 128, 256), encoder width (64, 128) and learning rate (3e-4, 1e-3): 48 runs per backbone. The run with the smallest calibrated relative set size on validation at α = 0.1 fixes depth, input and width for every later arm of that backbone. It then yields:

- the cross-entropy baseline at that selection, 3 seeds;
- a reference row on the raw 4,096-wide embeddings (depth, width and learning rate swept, 16 runs per backbone, 3 seeds at its own best); it is never selected and nothing inherits from it ([RESEARCHER], 2026-11-29);
- the per-step MLP floor (no cross-step context) at the same depth and input, its width and learning rate swept, 3 seeds;
- the arms that need no retraining (temperature scaling, length-normalised log-probability score, adaptive-set scores) and the trivial floors (random scores, error-position prior);
- the gradient-norm ratio of the classification loss to the set-size loss, which sets the set-size weights of the conformal arms.

Weight decay 0.1, dropout 0.3 and 20 epochs are fixed.

## Setup

Named in `scripts/experiments/c003_conformal_training_reduced_scorer/cp_ce_select/config.yaml`: datasets `actprm_first_error_16to60_v2` and `processbench_first_error_10plus_v1`, both model setups, metric `split_cp_cov_ineff_v1`. Inputs are the files of `cp_pca_inputs` and, for the raw-embedding rows, the two embedding caches.

## Stages

1. **Transformer sweep and selection** (`src/utils/cp_runs.py`, `src/utils/cp_train.py`): one process per card; a finished run is skipped.
2. **Raw-embedding reference sweep and selection.**
3. **MLP sweep and selection**: inherits depth and input from stage 1.
4. **Final seeds** of all three.
5. **Evaluation** (`evaluate.py`, `posthoc.py`), **gradient-norm ratio** (`grad_ratio.py`) and **figures** (`plots.py`), on the CPU.

Every run writes a step log (`<run>.steps.jsonl`, every 25 steps: classification loss, gradient norm of the classification loss, and the set-size loss and its gradient norm measured at temperatures 0.05 and 0.1 without being trained on) and a per-epoch history (validation metrics, exact 0.9 quantile of the label scores on the training tasks).

```bash
SMOKE=1 srun -p RTXA6Kq --gres=gpu:1 -c 4 bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_ce_select/script.sh
sbatch -p RTXA6Kq --gres=gpu:4 -c 16 -J ce_select -o assets/experiments/c003_conformal_training_reduced_scorer/cp_ce_select/logs/slurm-%j.out \
  --wrap "bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_ce_select/script.sh"
bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_ce_select/status.sh    # progress, and plots/latest_run.png of the newest run
uv run pytest src/experiments/c003_conformal_training_reduced_scorer/cp_ce_select src/utils -q
```

Outputs go to `assets/experiments/c003_conformal_training_reduced_scorer/cp_ce_select/`: `transformer/`, `full_width/` and `mlp/` (each with `sweep/`, `best.json`, `final/`), `results.json`, `results.md`, `grad_ratio.json` and `plots/` (`run_<backbone>.png`, `selection.png`). `transformer/best.json` is what the conformal-training experiments read.
