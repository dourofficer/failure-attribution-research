# cp_convergence_pilot

Epochs count from 1. A loss counts as converged after N epochs when the mean of its last 10% of epochs differs from the mean of the 10% before by less than 1% (src/utils/cp_convergence.py). *First N* is the smallest N (at least 10) at which training for N epochs would have counted as converged; *stays from N* is the smallest N from which every longer run up to the end would also have counted; *change, last 10%* and *converged* are for the full run. The losses are the mean training losses of each epoch (under the in-batch quantile the classification loss is taken on the second half of each batch). A fine-tune's epochs count from its start.

The best epoch has the lowest calibrated relative set size on validation at α = 0.1 (two fixed halves of the validation split, calibrate on one, score the other, both ways; the validation columns use the same protocol at each α). Test: calibrated on the calibration split, evaluated on the test split. Top-k: share of test traces whose true step is among the k highest-scored steps. The soft size is the log-probability set-size loss at the calibrated test threshold, to compare with the real test relative size.

## Convergence, qwen3_5_9b

| Run | Epochs | Cls: first N | Cls: stays from N | Cls: change, last 10% | Cls converged | Size: first N | Size: stays from N | Size: change, last 10% | Size converged | Best epoch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP, cross-entropy from scratch | 2 | never | never | 7.18% | **no** | not trained | | |  | 1 |
| 1-layer Transformer, cross-entropy from scratch | 2 | never | never | 51.22% | **no** | not trained | | |  | 1 |
| linear probe, cross-entropy from scratch | 2 | never | never | 19.95% | **no** | not trained | | |  | 1 |
| per-step MLP, fine-tuned: cross-entropy + set size, learned threshold | 2 | never | never | 2.62% | **no** | never | never | 16.19% | **no** | 1 |
| per-step MLP, fine-tuned: cross-entropy + set size, in-batch quantile | 2 | never | never | 0.43% | yes | never | never | 20.86% | **no** | 1 |
| per-step MLP, cross-entropy continued (control) | 2 | never | never | 2.59% | **no** | not trained | | |  | 1 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, learned threshold | 2 | never | never | 48.36% | **no** | never | never | 15.07% | **no** | 1 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, in-batch quantile | 2 | never | never | 21.59% | **no** | never | never | 26.68% | **no** | 1 |
| 1-layer Transformer, cross-entropy continued (control) | 2 | never | never | 48.44% | **no** | not trained | | |  | 1 |

## α = 0.05, target coverage 0.95, qwen3_5_9b

| Run | Checkpoint | Epoch | Val rel. size | Val coverage | Test rel. size | Test coverage | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-probability (τ 0.5) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP, cross-entropy from scratch | best | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.188 | 0.500 | 0.750 | 0.875 | 1.000 |
| per-step MLP, cross-entropy from scratch | last | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.125 | 0.500 | 0.562 | 0.875 | 1.000 |
| 1-layer Transformer, cross-entropy from scratch | best | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.375 | 0.562 | 0.688 | 0.812 | 1.000 |
| 1-layer Transformer, cross-entropy from scratch | last | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.375 | 0.562 | 0.688 | 0.812 | 1.000 |
| linear probe, cross-entropy from scratch | best | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.188 | 0.375 | 0.438 | 0.562 | 1.000 |
| linear probe, cross-entropy from scratch | last | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.250 | 0.500 | 0.625 | 0.750 | 1.000 |
| per-step MLP, fine-tuned: cross-entropy + set size, learned threshold | best | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.188 | 0.625 | 0.750 | 0.812 | 1.000 |
| per-step MLP, fine-tuned: cross-entropy + set size, learned threshold | last | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.250 | 0.625 | 0.688 | 0.875 | 1.000 |
| per-step MLP, fine-tuned: cross-entropy + set size, in-batch quantile | best | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.375 | 0.562 | 0.688 | 0.750 | 1.000 |
| per-step MLP, fine-tuned: cross-entropy + set size, in-batch quantile | last | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.312 | 0.562 | 0.750 | 0.812 | 1.000 |
| per-step MLP, cross-entropy continued (control) | best | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.188 | 0.625 | 0.750 | 0.812 | 1.000 |
| per-step MLP, cross-entropy continued (control) | last | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.250 | 0.562 | 0.688 | 0.875 | 1.000 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, learned threshold | best | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.250 | 0.688 | 0.688 | 0.812 | 1.000 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, learned threshold | last | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.375 | 0.625 | 0.875 | 0.938 | 1.000 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, in-batch quantile | best | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.250 | 0.500 | 0.688 | 0.812 | 1.000 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, in-batch quantile | last | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.188 | 0.562 | 0.812 | 0.938 | 1.000 |
| 1-layer Transformer, cross-entropy continued (control) | best | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.250 | 0.688 | 0.688 | 0.812 | 1.000 |
| 1-layer Transformer, cross-entropy continued (control) | last | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.312 | 0.625 | 0.875 | 0.938 | 1.000 |

## α = 0.1, target coverage 0.9, qwen3_5_9b

| Run | Checkpoint | Epoch | Val rel. size | Val coverage | Test rel. size | Test coverage | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-probability (τ 0.5) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP, cross-entropy from scratch | best | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.188 | 0.500 | 0.750 | 0.875 | 0.885 |
| per-step MLP, cross-entropy from scratch | last | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.125 | 0.500 | 0.562 | 0.875 | 0.823 |
| 1-layer Transformer, cross-entropy from scratch | best | 1 | 1.000 | 1.000 | 0.923 | 1.000 | 15.88 | 0.375 | 0.562 | 0.688 | 0.812 | 0.894 |
| 1-layer Transformer, cross-entropy from scratch | last | 2 | 1.000 | 1.000 | 0.883 | 1.000 | 15.19 | 0.375 | 0.562 | 0.688 | 0.812 | 0.862 |
| linear probe, cross-entropy from scratch | best | 1 | 1.000 | 1.000 | 0.704 | 0.750 | 12.06 | 0.188 | 0.375 | 0.438 | 0.562 | 0.615 |
| linear probe, cross-entropy from scratch | last | 2 | 1.000 | 1.000 | 0.803 | 0.938 | 13.88 | 0.250 | 0.500 | 0.625 | 0.750 | 0.746 |
| per-step MLP, fine-tuned: cross-entropy + set size, learned threshold | best | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.188 | 0.625 | 0.750 | 0.812 | 0.772 |
| per-step MLP, fine-tuned: cross-entropy + set size, learned threshold | last | 2 | 1.000 | 1.000 | 0.933 | 1.000 | 16.00 | 0.250 | 0.625 | 0.688 | 0.875 | 0.727 |
| per-step MLP, fine-tuned: cross-entropy + set size, in-batch quantile | best | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.375 | 0.562 | 0.688 | 0.750 | 0.773 |
| per-step MLP, fine-tuned: cross-entropy + set size, in-batch quantile | last | 2 | 1.000 | 1.000 | 0.972 | 1.000 | 16.69 | 0.312 | 0.562 | 0.750 | 0.812 | 0.739 |
| per-step MLP, cross-entropy continued (control) | best | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 17.19 | 0.188 | 0.625 | 0.750 | 0.812 | 0.774 |
| per-step MLP, cross-entropy continued (control) | last | 2 | 1.000 | 1.000 | 0.936 | 1.000 | 16.06 | 0.250 | 0.562 | 0.688 | 0.875 | 0.728 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, learned threshold | best | 1 | 1.000 | 1.000 | 0.750 | 1.000 | 12.94 | 0.250 | 0.688 | 0.688 | 0.812 | 0.726 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, learned threshold | last | 2 | 1.000 | 1.000 | 0.690 | 1.000 | 11.88 | 0.375 | 0.625 | 0.875 | 0.938 | 0.679 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, in-batch quantile | best | 1 | 1.000 | 1.000 | 0.794 | 1.000 | 13.69 | 0.250 | 0.500 | 0.688 | 0.812 | 0.782 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, in-batch quantile | last | 2 | 1.000 | 1.000 | 0.638 | 1.000 | 11.00 | 0.188 | 0.562 | 0.812 | 0.938 | 0.652 |
| 1-layer Transformer, cross-entropy continued (control) | best | 1 | 1.000 | 1.000 | 0.725 | 1.000 | 12.50 | 0.250 | 0.688 | 0.688 | 0.812 | 0.711 |
| 1-layer Transformer, cross-entropy continued (control) | last | 2 | 1.000 | 1.000 | 0.691 | 1.000 | 11.88 | 0.312 | 0.625 | 0.875 | 0.938 | 0.674 |

## α = 0.2, target coverage 0.8, qwen3_5_9b

| Run | Checkpoint | Epoch | Val rel. size | Val coverage | Test rel. size | Test coverage | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-probability (τ 0.5) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP, cross-entropy from scratch | best | 1 | 0.762 | 0.812 | 0.911 | 1.000 | 15.44 | 0.188 | 0.500 | 0.750 | 0.875 | 0.589 |
| per-step MLP, cross-entropy from scratch | last | 2 | 0.698 | 0.938 | 0.739 | 1.000 | 12.50 | 0.125 | 0.500 | 0.562 | 0.875 | 0.582 |
| 1-layer Transformer, cross-entropy from scratch | best | 1 | 0.490 | 0.812 | 0.554 | 0.812 | 9.56 | 0.375 | 0.562 | 0.688 | 0.812 | 0.525 |
| 1-layer Transformer, cross-entropy from scratch | last | 2 | 0.591 | 0.938 | 0.495 | 0.812 | 8.56 | 0.375 | 0.562 | 0.688 | 0.812 | 0.498 |
| linear probe, cross-entropy from scratch | best | 1 | 0.664 | 0.875 | 0.531 | 0.625 | 9.06 | 0.188 | 0.375 | 0.438 | 0.562 | 0.519 |
| linear probe, cross-entropy from scratch | last | 2 | 0.598 | 0.875 | 0.530 | 0.750 | 9.12 | 0.250 | 0.500 | 0.625 | 0.750 | 0.493 |
| per-step MLP, fine-tuned: cross-entropy + set size, learned threshold | best | 1 | 0.699 | 0.938 | 0.801 | 1.000 | 13.62 | 0.188 | 0.625 | 0.750 | 0.812 | 0.618 |
| per-step MLP, fine-tuned: cross-entropy + set size, learned threshold | last | 2 | 0.793 | 0.938 | 0.777 | 1.000 | 13.25 | 0.250 | 0.625 | 0.688 | 0.875 | 0.635 |
| per-step MLP, fine-tuned: cross-entropy + set size, in-batch quantile | best | 1 | 0.701 | 0.938 | 0.882 | 1.000 | 15.12 | 0.375 | 0.562 | 0.688 | 0.750 | 0.643 |
| per-step MLP, fine-tuned: cross-entropy + set size, in-batch quantile | last | 2 | 0.774 | 0.938 | 0.809 | 1.000 | 13.81 | 0.312 | 0.562 | 0.750 | 0.812 | 0.644 |
| per-step MLP, cross-entropy continued (control) | best | 1 | 0.699 | 0.938 | 0.797 | 1.000 | 13.56 | 0.188 | 0.625 | 0.750 | 0.812 | 0.616 |
| per-step MLP, cross-entropy continued (control) | last | 2 | 0.792 | 0.938 | 0.795 | 1.000 | 13.56 | 0.250 | 0.562 | 0.688 | 0.875 | 0.640 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, learned threshold | best | 1 | 0.595 | 0.938 | 0.542 | 0.938 | 9.31 | 0.250 | 0.688 | 0.688 | 0.812 | 0.542 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, learned threshold | last | 2 | 0.637 | 0.938 | 0.558 | 0.938 | 9.62 | 0.375 | 0.625 | 0.875 | 0.938 | 0.547 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, in-batch quantile | best | 1 | 0.623 | 0.938 | 0.492 | 0.875 | 8.50 | 0.250 | 0.500 | 0.688 | 0.812 | 0.496 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, in-batch quantile | last | 2 | 0.612 | 0.812 | 0.553 | 0.938 | 9.56 | 0.188 | 0.562 | 0.812 | 0.938 | 0.552 |
| 1-layer Transformer, cross-entropy continued (control) | best | 1 | 0.602 | 0.938 | 0.531 | 0.938 | 9.12 | 0.250 | 0.688 | 0.688 | 0.812 | 0.531 |
| 1-layer Transformer, cross-entropy continued (control) | last | 2 | 0.637 | 0.938 | 0.572 | 0.938 | 9.88 | 0.312 | 0.625 | 0.875 | 0.938 | 0.560 |
