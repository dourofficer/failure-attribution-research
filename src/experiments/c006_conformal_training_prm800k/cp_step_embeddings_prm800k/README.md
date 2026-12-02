# cp_step_embeddings_prm800k

**Campaign:** `docs/campaigns/2026-12-01-C006_conformal_training_prm800k/` (node D006)

## What it does

Builds the problem-disjoint splits of failed PRM800K traces (label: the first step a human rated −1) and caches frozen Qwen3.5-9B step embeddings for every kept trace, so that every scorer in the campaign trains and is evaluated on the same cached inputs. Adapted from C002's `cp_step_embeddings`; the cache format is the same, so `src.utils.cp_data.load_cache(<emb>, 24)` reads it and returns the splits test, cal, val, train_size and train_cls from the chunks' own split labels. ProcessBench is not embedded here: its activations are read from the C002 cache.

## Setup

Named in `scripts/experiments/c006_conformal_training_prm800k/cp_step_embeddings_prm800k/config.yaml`:

- dataset `prm800k_first_error_10to60_v1`: failed traces of 10 to 60 steps, no blank step; every problem whose whitespace-normalised prompt appears in ProcessBench is dropped whole; problems are ordered by a seeded hash and cut into 1,000 test, 1,000 calibration, 1,000 validation, 1,200 `train_size` and the rest `train_cls`; every kept trace of a problem goes to that problem's split.
- model `qwen3_5_9b_frozen_v2`: the text decoder of Qwen3.5-9B (copy on the cluster) in bf16, hidden states 8, 16, 24 and 32 of 32, mean-pooled over the tokens of each step.

## Stages

1. **splits** (CPU, `splits.py`): filter, drop the ProcessBench problems, assign whole problems to splits; writes `splits/<dataset_id>.jsonl`, `splits/summary.json` (drops per reason, problems and traces per split, length statistics) and a first `results.md`.
2. **extract** (GPU, `extract.py`): one forward pass per trace, chunks of 256 traces dealt over the shards (one or more processes per card; with more than one on an `Exclusive_Process` card the script starts CUDA MPS); a chunk on disk is skipped. Each shard records in `emb/kernels_shard*.json` whether the linear-attention layers ran on `flash-linear-attention` or the PyTorch fallback. `pooling.py` holds the trace formatting, token-to-step assignment and pooling.
3. **verify** (CPU, `verify.py`): checks every chunk against the splits (ids, splits, lengths, labels, row counts, finite values), that no problem sits in two splits, that all shards used the same kernels, and that `load_cache(emb, 24)` gives back the split traces; writes `manifest.json` and the final `results.md`.

```bash
SMOKE=1 bash scripts/experiments/c006_conformal_training_prm800k/cp_step_embeddings_prm800k/script.sh          # rehearsal, 3 problems per split (needs a GPU)
STAGES=splits bash scripts/experiments/c006_conformal_training_prm800k/cp_step_embeddings_prm800k/script.sh    # splits only, CPU
bash scripts/experiments/c006_conformal_training_prm800k/cp_step_embeddings_prm800k/script.sh                  # real run, inside a Slurm job
bash scripts/experiments/c006_conformal_training_prm800k/cp_step_embeddings_prm800k/status.sh                  # progress
UV_NO_SYNC=1 uv run pytest src/experiments/c006_conformal_training_prm800k/cp_step_embeddings_prm800k -q       # tests
```

Outputs go to `assets/experiments/c006_conformal_training_prm800k/cp_step_embeddings_prm800k/`: `splits/`, `emb/chunk*.npz` (step embeddings of all traces concatenated in split order, one float16 array per kept layer), `manifest.json` and `results.md`.

**Kernels.** On the H100 nodes `flash-linear-attention` is importable, so the gated-delta-rule layers run on its kernel (`causal_conv1d` is not installed and stays on PyTorch). The C002 ProcessBench cache was made on RTX 3090 with the PyTorch fallback. Re-embedding 40 of those ProcessBench traces on an H100 gives a median relative difference of 0.4% at layer 24 with either kernel, so the gap to the C002 cache comes from the hardware, not from the kernel.
