# Worklog: cp_step_embeddings_prm800k

## 2026-12-01: Full extraction of layer activations for PRM800K

```
Run:      Problem-disjoint splits of prm800k_first_error_10to60_v1 and mean-pooled step activations of frozen Qwen3.5-9B (layers 8, 16, 24, 32) for its 41,816 traces
Command:  bash scripts/experiments/c006_conformal_training_prm800k/cp_step_embeddings_prm800k/script.sh   (Slurm job 1131045: sbatch -p PH100q -w node06 --gres=gpu:4 -c 16 --mem=160G -t 01:30:00)
Needs:    4 H100 on node06, ~0.4 h
Writes:   assets/experiments/c006_conformal_training_prm800k/cp_step_embeddings_prm800k/ (splits/, emb/ about 21 GiB, manifest.json, results.md)
Smoke:    passed, 70 traces (3 problems per split), 2 minutes, 1 H100
Resume:   yes, skips finished chunk files (256 traces each)
Decides:  None (data preparation); the cache must pass verify.py (ids, splits, lengths, labels, finite values, no problem in two splits, one kernel on all shards)
```

**Splits (final, built on the login node before the launch).** 73,583 traces read; dropped 9,968 without an error and 18,526 shorter than 10 steps; 45,089 traces over 8,685 problems remain; the ProcessBench exclusion drops 643 problems (3,273 traces); kept 41,816 traces over 8,042 problems. Test 1,000 problems / 5,356 traces; calibration 1,000 / 5,327; validation 1,000 / 4,981; training set-size part 1,200 / 6,116; training classification part 3,842 / 20,036. Every split: median 15 steps, median error index 5, mean 1/T about 0.067, error at the first step in 6 to 7% and at the last in 2% of traces (`assets/experiments/c006_conformal_training_prm800k/cp_step_embeddings_prm800k/splits/summary.json`).

**Note on ProcessBench.** The existing ProcessBench activations (C002, RTX 3090, PyTorch fallback for the linear-attention layers) differ from activations recomputed on an H100 by a median of 0.4% at layer 24 (maximum 4 to 5%, cosine at least 0.998), with either kernel; the difference comes from the hardware. PRM800K is extracted with the fast kernel on H100 only. Using ProcessBench as an external test therefore carries this shift unless it is re-embedded on an H100.

## 2026-12-01: result (job 1131045, completed in 12.5 minutes)

**What was run.** Four shards, one per H100, extracted the mean-pooled step activations of all 41,816 traces, then `verify.py` checked the cache.

**Result.** `assets/experiments/c006_conformal_training_prm800k/cp_step_embeddings_prm800k/results.md` and `manifest.json`: 41,816 traces, 688,358 steps, hidden states 8, 16, 24 and 32, width 4,096, float16, 164 chunks, 21.0 GiB in `emb/`. Formatted traces have a median of 677 tokens (maximum 1,634). All shards used the same linear-attention kernel (`chunk_gated_delta_rule` from `flash-linear-attention`). An independent load of layer 24 with `load_cache` gives test 5,356 traces / 88,559 steps, cal 5,327 / 87,520, val 4,981 / 82,003, train_size 6,116 / 100,390, train_cls 20,036 / 329,886; 41,816 distinct ids, every label inside its trace, no non-finite value.

**Insight.** None beyond the data: the cache is 2.6 times the ActPRM training set in traces, but it covers only 5,042 training problems (median 3 traces per problem), so the traces are correlated.

**Rules out.** Nothing about the research question. It rules out a problem shared between two splits, a ProcessBench problem in any split, and mixed kernels across shards as sources of error in later experiments.

**Meaning for the question.** The inputs of every later C006 experiment are ready. [RESEARCHER] decided on 2026-12-01 to keep all traces (no further sampling).
