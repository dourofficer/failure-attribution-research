# Worklog: cp_step_embeddings_qwen3_emb8b

## 2026-11-29: full run launched (Slurm job 1130273)

```
Run:      Cache frozen Qwen3-Embedding-8B step embeddings (layers 9/18/27/36, mean-pooled per step) for the 13,527 C002 traces, with the 8,000 / 2,000 training cut
Command:  sbatch -p RTXA6Kq --gres=gpu:2 -c 8 -J emb8b -o assets/experiments/c003_conformal_training_reduced_scorer/cp_step_embeddings_qwen3_emb8b/logs/slurm-%j.out --wrap "bash scripts/experiments/c003_conformal_training_reduced_scorer/cp_step_embeddings_qwen3_emb8b/script.sh"
Needs:    2 cards (two model copies per card), ~0.5 hour
Writes:   assets/experiments/c003_conformal_training_reduced_scorer/cp_step_embeddings_qwen3_emb8b/{splits,emb,manifest.json}, ~8 GB
Smoke:    passed, 96 traces (16 per split), 0.7 minutes, 1 card
Resume:   yes, skips finished chunks of 256 traces
Decides:  None (verify must pass: 53 chunks, ids, lengths and labels identical to the C002 Qwen3.5-9B cache, in the same order)
```

- **What was run:** "go" from [RESEARCHER] on 2026-11-29. Job 1130273 started on `node16`. New setups: `model/qwen3_embedding_8b_frozen_v1`, `dataset/actprm_first_error_16to60_v2`.
- **Smoke findings:** about 5 traces per second for one process; one model copy peaks at 16 GB on a 5,750-token input, so two copies per 48 GB card are expected to fit, but the smoke ran a single copy (one chunk). Mean step-embedding norm by depth 42 / 70 / 244 / 86; adjacent-step cosine in one trace 0.90 / 0.83 / 0.88 / 0.74. The smoke cache lined up with the C002 cache as an ordered subset.
- **Result:** pending.

## 2026-11-29: two of four shards failed at start; rerun queued (Slurm job 1130275)

- **What happened:** in job 1130273 the second process on each card (shards 0 and 3) died at model load with `CUDA error: CUDA-capable device(s) is/are busy or unavailable`. The cards on `node16` accept one process each (exclusive compute mode), so two model copies per card cannot run here whatever the memory. Shards 1 and 2 kept running; the job will end as failed once they finish, with their chunks on disk.
- **What was run:** job 1130275, the same command with `PROCS_PER_GPU=1` on 2 cards, held until 1130273 ends (`--dependency=afterany`); it skips the chunks on disk and extracts the other half.
- **What it rules out:** more than one process per card on this cluster. The smoke run could not show it because it had a single chunk and so a single process. Every later experiment must plan one process per card.

## 2026-11-29: result (jobs 1130273 and 1130275)

- **What was run:** job 1130273 ended as failed after 13.8 minutes with 2 of its 4 shards complete; the rerun 1130275 (one process per card, 2 cards) extracted the rest in 15.1 minutes and ran the verification. The script's default is now one process per card.
- **Result:** `assets/experiments/c003_conformal_training_reduced_scorer/cp_step_embeddings_qwen3_emb8b/emb` (53 chunks, 7.9 GB) and `manifest.json`. 13,527 traces and 256,648 steps: `actprm` 8,000 / 2,000 training, 1,000 each for validation, calibration and test; `processbench` 527. Layers 9, 18, 27, 36, width 4,096. Token counts per trace: median 1,247, 99th percentile 4,455, maximum 5,654. Verification passed: ids, lengths and labels are identical to the C002 Qwen3.5-9B cache, in the same order.
- **Insight:** about 5 traces per second per card, so two cards do the whole set in under half an hour; nothing was truncated.
- **What it rules out:** any difference in traces, labels or order between the two backbones' caches. A difference between backbones downstream cannot come from the data.
- **For the campaign's question:** nothing yet; this is the second backbone's input.
