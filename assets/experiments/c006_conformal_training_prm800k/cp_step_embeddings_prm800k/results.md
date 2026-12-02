# cp_step_embeddings_prm800k: results

## Dataset `prm800k_first_error_10to60_v1`

Traces seen: 73,583. Dropped by the filter: no_error 9,968, too_short 18,526, too_long 0, empty_step 0.

Kept before the ProcessBench exclusion: 45,089 traces of 8,685 problems. Dropped for a prompt shared with ProcessBench: 643 problems, 3,273 traces. Kept: 41,816 traces of 8,042 problems; 0 problems in reserve.

| split | problems | traces | traces/problem (median, max) | steps min | median | mean | p90 | max | error index median | error at first | error at last | mean 1/T |
| ----- | -------- | ------ | ---------------------------- | --------- | ------ | ---- | --- | --- | ------------------ | -------------- | ------------- | -------- |
| test | 1,000 | 5,356 | 3, 22 | 10 | 15 | 16.53 | 24.5 | 53 | 5 | 6.9% | 1.6% | 0.0668 |
| cal | 1,000 | 5,327 | 3, 20 | 10 | 15 | 16.43 | 24 | 53 | 5 | 6.7% | 2.1% | 0.0671 |
| val | 1,000 | 4,981 | 3, 24 | 10 | 15 | 16.46 | 24 | 47 | 5 | 6.3% | 1.8% | 0.0669 |
| train_size | 1,200 | 6,116 | 3, 23 | 10 | 15 | 16.41 | 25 | 46 | 5 | 6.6% | 2.2% | 0.0675 |
| train_cls | 3,842 | 20,036 | 3, 23 | 10 | 15 | 16.46 | 24 | 57 | 5 | 6.7% | 2.1% | 0.0670 |
| all | 8,042 | 41,816 | 3, 24 | 10 | 15 | 16.46 | 24 | 57 | 5 | 6.6% | 2.0% | 0.0671 |

## Cache

41,816 traces, 688,358 steps; hidden states [8, 16, 24, 32], width 4096, float16; 164 chunks, 21.0 GiB in `emb/`. Formatted traces: median 677 tokens, 99th percentile 1,281, maximum 1,634. Linear-attention kernels: {'causal_conv1d_fn': 'torch', 'chunk_gated_delta_rule': 'fla'}.
