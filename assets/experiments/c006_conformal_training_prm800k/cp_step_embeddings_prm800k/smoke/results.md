# cp_step_embeddings_prm800k: results

**Smoke run:** only the first problems of every split are written; drop counts are for the full file.

## Dataset `prm800k_first_error_10to60_v1`

Traces seen: 73,583. Dropped by the filter: no_error 9,968, too_short 18,526, too_long 0, empty_step 0.

Kept before the ProcessBench exclusion: 45,089 traces of 8,685 problems. Dropped for a prompt shared with ProcessBench: 643 problems, 3,273 traces. Kept: 41,816 traces of 8,042 problems; 0 problems in reserve.

| split | problems | traces | traces/problem (median, max) | steps min | median | mean | p90 | max | error index median | error at first | error at last | mean 1/T |
| ----- | -------- | ------ | ---------------------------- | --------- | ------ | ---- | --- | --- | ------------------ | -------------- | ------------- | -------- |
| test | 3 | 9 | 3, 5 | 10 | 14 | 14.33 | 20 | 20 | 5 | 0.0% | 0.0% | 0.0734 |
| cal | 3 | 16 | 4, 8 | 10 | 12.5 | 13.50 | 18.5 | 20 | 4.5 | 18.8% | 6.2% | 0.0780 |
| val | 3 | 15 | 4, 10 | 11 | 17 | 17.87 | 25.4 | 31 | 7 | 0.0% | 0.0% | 0.0602 |
| train_size | 3 | 14 | 3, 9 | 10 | 15 | 17.64 | 24 | 34 | 5 | 0.0% | 14.3% | 0.0647 |
| train_cls | 3 | 16 | 7, 7 | 10 | 18.5 | 18.94 | 27.5 | 30 | 4 | 0.0% | 0.0% | 0.0599 |
| all | 15 | 70 | 4, 10 | 10 | 15 | 16.61 | 24.1 | 34 | 5 | 4.3% | 4.3% | 0.0668 |

## Cache

70 traces, 1,163 steps; hidden states [8, 16, 24, 32], width 4096, float16; 1 chunks, 0.0 GiB in `emb/`. Formatted traces: median 612 tokens, 99th percentile 1,237, maximum 1,258. Linear-attention kernels: {'causal_conv1d_fn': 'torch', 'chunk_gated_delta_rule': 'fla'}.
