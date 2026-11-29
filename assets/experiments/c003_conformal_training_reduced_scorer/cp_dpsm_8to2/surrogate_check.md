## qwen3_5_9b

| Model | hard_rel_size | soft_tau0.1 | soft_tau0.05 | soft_tau0.01 | soft_log_tau0.5 | within_one_tau0.05 | top1 | top3 | top5 | top8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline | 0.452 | 0.557 | 0.573 | 0.539 | 0.456 | 0.815 | 0.381 | 0.651 | 0.766 | 0.871 |
| reference: raw 4,096-wide embeddings | 0.392 | 0.554 | 0.565 | 0.527 | 0.396 | 0.836 | 0.413 | 0.685 | 0.798 | 0.890 |
| conformal training, learned threshold | 0.469 | 0.559 | 0.577 | 0.556 | 0.472 | 0.815 | 0.371 | 0.648 | 0.758 | 0.859 |
| conformal training, in-batch quantile | 0.464 | 0.551 | 0.565 | 0.524 | 0.463 | 0.818 | 0.373 | 0.649 | 0.765 | 0.862 |

## qwen3_emb8b

| Model | hard_rel_size | soft_tau0.1 | soft_tau0.05 | soft_tau0.01 | soft_log_tau0.5 | within_one_tau0.05 | top1 | top3 | top5 | top8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross-entropy baseline | 0.541 | 0.567 | 0.594 | 0.598 | 0.529 | 0.783 | 0.266 | 0.531 | 0.675 | 0.814 |
| reference: raw 4,096-wide embeddings | 0.483 | 0.559 | 0.578 | 0.555 | 0.479 | 0.809 | 0.324 | 0.581 | 0.715 | 0.843 |
| conformal training, learned threshold | 0.563 | 0.572 | 0.601 | 0.635 | 0.559 | 0.799 | 0.260 | 0.530 | 0.673 | 0.818 |
| conformal training, in-batch quantile | 0.557 | 0.560 | 0.588 | 0.593 | 0.537 | 0.789 | 0.254 | 0.523 | 0.679 | 0.818 |
