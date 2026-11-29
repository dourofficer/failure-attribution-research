# cp_dpsm_8to2

**Campaign:** `docs/campaigns/2026-11-29-C003_conformal_training_reduced_scorer/` (node D003)

## What it does

Conformal training as in Algorithm 1 of Work Package 1, for each backbone at the depth, input and encoder width that `cp_ce_select` picked: cross-entropy on 8,000 training tasks, the soft set-size loss on the other 2,000, and a threshold moved by a pinball step after every batch towards the 0.9 quantile of the label scores. Batch 256, 20 epochs, weight decay 0.1, dropout 0.3.

Its training has no code of its own: the config selects the mode in the shared trainer (`src/utils/cp_train.py`), the shared runner sweeps, selects and reruns per backbone (`src/utils/cp_runs.py`), and the shared report evaluates (`src/utils/cp_runs_report.py`).

## Setup

Named in `scripts/experiments/c003_conformal_training_reduced_scorer/cp_dpsm_8to2/config.yaml`: datasets `actprm_first_error_16to60_v2` and `processbench_first_error_10plus_v1`, both model setups, metric `split_cp_cov_ineff_v1`. Inputs are the files of `cp_pca_inputs` (or the raw embedding caches, if the selection chose full width) and `cp_ce_select/transformer/best.json`. The set-size weights are 1, 3 and 10: r/10, r/3 and r for a gradient-norm ratio r of about 10, measured in `cp_ce_select/grad_ratio.json` (6 to 8 at temperature 0.05, 15 to 20 at 0.1, after the first epoch, on both backbones).

## Stages

1. **Sweep and selection:** 3 set-size weights × 2 temperatures (0.05, 0.1) × 2 threshold step sizes (0.02, 0.05) × 2 learning rates (3e-4, 1e-3), 24 runs per backbone, seed 0, one process per card; each run keeps the epoch with the lowest calibrated relative set size on validation at α = 0.1, and the best run per backbone goes to `dpsm/best.json`.
2. **Final seeds:** the selection of each backbone with seeds 0, 1, 2.
3. **Evaluation:** split conformal calibration on the calibration split (the training threshold is discarded), coverage and set size on the held-out test split and on ProcessBench at α = 0.05, 0.1, 0.2, beside the cross-entropy baseline of `cp_ce_select`; the training threshold against the exact quantile at the selected epoch; best validation set size per swept value; one figure of the selected run per backbone.

Every run writes a step log (`<run>.steps.jsonl`, every 25 steps: both losses, the threshold, the gradient norm of each loss) and a per-epoch history.

```bash
SMOKE=1 srun -p RTXA6Kq --gres=gpu:1 -c 4 bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_dpsm_8to2/script.sh
sbatch -p RTXA6Kq --gres=gpu:2 -c 8 -J dpsm -o assets/experiments/c003_conformal_training_reduced_scorer/cp_dpsm_8to2/logs/slurm-%j.out \
  --wrap "bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_dpsm_8to2/script.sh"
bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_dpsm_8to2/status.sh    # progress, and plots/latest_run.png of the newest run
uv run pytest src/utils -q
```

Outputs go to `assets/experiments/c003_conformal_training_reduced_scorer/cp_dpsm_8to2/`: `dpsm/` (`sweep/`, `best.json`, `final/`), `results.json`, `results.md` and `plots/run_<backbone>.png`. The code is tested in `src/utils/tests/test_cp_core.py` and `test_cp_c003.py`.

## Post-hoc check

`surrogate_check.py` (no GPU) reads the saved final runs of the cross-entropy baseline, the raw-embedding reference and both conformal arms, and compares the soft set size the conformal arms trained on with the real set size, on `1 − π` and on log-probabilities, plus top-k hit rates. It writes `surrogate_check.json` and `surrogate_check.md` to this experiment's output folder.

```bash
uv run python -m src.experiments.c003_conformal_training_reduced_scorer.cp_dpsm_8to2.surrogate_check
```
