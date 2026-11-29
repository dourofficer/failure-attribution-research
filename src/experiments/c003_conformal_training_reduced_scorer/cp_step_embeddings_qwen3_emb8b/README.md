# cp_step_embeddings_qwen3_emb8b

**Campaign:** `docs/campaigns/2026-11-29-C003_conformal_training_reduced_scorer/` (node D003)

## What it does

Caches frozen Qwen3-Embedding-8B step embeddings for the same traces, in the same order, as the Qwen3.5-9B cache of campaign C002, and writes the splits with the 8,000 / 2,000 training cut that C003 uses. The code is a copy of C002's `cp_step_embeddings` (experiments never import from each other) with one addition: the verify stage checks the new cache against the C002 one.

## Setup

Named in `scripts/experiments/c003_conformal_training_reduced_scorer/cp_step_embeddings_qwen3_emb8b/config.yaml`:

- dataset `actprm_first_error_16to60_v2`: the tasks and order of `v1` (1,000 test, 1,000 calibration, 1,000 validation), with the 10,000 training tasks cut 8,000 / 2,000 between the classification loss and the set-size loss.
- dataset `processbench_first_error_10plus_v1`: every failed ProcessBench task with 10 or more steps, as the external test.
- model `qwen3_embedding_8b_frozen_v1`: Qwen3-Embedding-8B (local copy, 36 layers, width 4,096) in bf16, hidden states at 25/50/75/100% depth (layers 9, 18, 27, 36), mean-pooled over the tokens of each step.

## Stages

1. **splits** (CPU, `splits.py`): filter, keep one trace per task, order tasks by a seeded hash and cut them into splits.
2. **extract** (GPU, `extract.py`): one forward pass per trace, two processes per card, chunks of 256 traces; a chunk on disk is skipped. `pooling.py` holds the trace formatting, token-to-step assignment and pooling.
3. **verify** (CPU, `verify.py`): checks every chunk against the splits, checks ids, lengths and labels against the C002 cache (`params.reference_cache`), and writes `manifest.json`.

```bash
# the login node has no GPU: every launch goes through Slurm
SMOKE=1 srun -p RTXA6Kq --gres=gpu:1 -c 4 bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_step_embeddings_qwen3_emb8b/script.sh
sbatch -p RTXA6Kq --gres=gpu:2 -c 8 -J emb8b -o assets/experiments/c003_conformal_training_reduced_scorer/cp_step_embeddings_qwen3_emb8b/logs/slurm-%j.out \
  --wrap "bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_step_embeddings_qwen3_emb8b/script.sh"
bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_step_embeddings_qwen3_emb8b/status.sh    # progress, from the login node
uv run pytest src/experiments/c003_conformal_training_reduced_scorer/cp_step_embeddings_qwen3_emb8b -q      # tests
```

Outputs go to `assets/experiments/c003_conformal_training_reduced_scorer/cp_step_embeddings_qwen3_emb8b/`: `splits/<dataset_id>.jsonl`, `emb/chunk*.npz` (step embeddings of all traces concatenated in split order, one float16 array per kept layer) and `manifest.json`. The `split` field of this cache carries the 8,000 / 2,000 cut; the C002 Qwen3.5-9B cache still carries 5,000 / 5,000, so a reader of that cache takes the split of each trace from here, by id.
