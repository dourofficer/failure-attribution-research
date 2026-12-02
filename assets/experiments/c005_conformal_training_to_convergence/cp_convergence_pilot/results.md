# cp_convergence_pilot

Epochs count from 1. A loss counts as converged after N epochs when the mean of its last 10% of epochs differs from the mean of the 10% before by less than 1% (src/utils/cp_convergence.py). *First N* is the smallest N (at least 10) at which training for N epochs would have counted as converged; *stays from N* is the smallest N from which every longer run up to the end would also have counted; *change, last 10%* and *converged* are for the full run. The losses are the mean training losses of each epoch (under the in-batch quantile the classification loss is taken on the second half of each batch). A fine-tune's epochs count from its start.

The best epoch has the lowest calibrated relative set size on validation at α = 0.1 (two fixed halves of the validation split, calibrate on one, score the other, both ways; the validation columns use the same protocol at each α). Test: calibrated on the calibration split, evaluated on the test split. Top-k: share of test traces whose true step is among the k highest-scored steps. The soft size is the log-probability set-size loss at the calibrated test threshold, to compare with the real test relative size.

## Convergence, qwen3_5_9b

| Run | Epochs | Cls: first N | Cls: stays from N | Cls: change, last 10% | Cls converged | Size: first N | Size: stays from N | Size: change, last 10% | Size converged | Best epoch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP, cross-entropy from scratch | 300 | 10 | never | 35.58% | **no** | not trained | | |  | 6 |
| 1-layer Transformer, cross-entropy from scratch | 300 | 39 | never | 12.83% | **no** | not trained | | |  | 4 |
| linear probe, cross-entropy from scratch | 300 | 10 | 18 | 0.18% | yes | not trained | | |  | 5 |
| per-step MLP, fine-tuned: cross-entropy + set size, learned threshold | 150 | 35 | never | 1.43% | **no** | 10 | 65 | 0.04% | yes | 117 |
| per-step MLP, fine-tuned: cross-entropy + set size, in-batch quantile | 150 | 72 | never | 4.66% | **no** | 19 | never | 1.23% | **no** | 87 |
| per-step MLP, cross-entropy continued (control) | 150 | 113 | never | 44.14% | **no** | not trained | | |  | 88 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, learned threshold | 150 | 14 | never | 3.58% | **no** | 10 | 53 | 0.29% | yes | 87 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, in-batch quantile | 150 | 24 | never | 8.57% | **no** | 12 | 140 | 0.45% | yes | 56 |
| 1-layer Transformer, cross-entropy continued (control) | 150 | never | never | 29.80% | **no** | not trained | | |  | 52 |

## α = 0.05, target coverage 0.95, qwen3_5_9b

| Run | Checkpoint | Epoch | Val rel. size | Val coverage | Test rel. size | Test coverage | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-probability (τ 0.5) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP, cross-entropy from scratch | best | 6 | 0.612 | 0.950 | 0.557 | 0.941 | 10.33 | 0.408 | 0.673 | 0.784 | 0.876 | 0.548 |
| per-step MLP, cross-entropy from scratch | last | 300 | 0.763 | 0.954 | 0.720 | 0.951 | 13.82 | 0.317 | 0.563 | 0.704 | 0.825 | 0.718 |
| 1-layer Transformer, cross-entropy from scratch | best | 4 | 0.601 | 0.951 | 0.563 | 0.942 | 10.48 | 0.404 | 0.673 | 0.788 | 0.869 | 0.557 |
| 1-layer Transformer, cross-entropy from scratch | last | 300 | 0.727 | 0.949 | 0.743 | 0.956 | 14.15 | 0.337 | 0.589 | 0.714 | 0.828 | 0.739 |
| linear probe, cross-entropy from scratch | best | 5 | 0.639 | 0.950 | 0.621 | 0.944 | 11.41 | 0.365 | 0.644 | 0.757 | 0.873 | 0.599 |
| linear probe, cross-entropy from scratch | last | 300 | 0.673 | 0.952 | 0.659 | 0.945 | 12.19 | 0.360 | 0.634 | 0.760 | 0.862 | 0.641 |
| per-step MLP, fine-tuned: cross-entropy + set size, learned threshold | best | 117 | 0.741 | 0.947 | 0.731 | 0.950 | 14.17 | 0.313 | 0.569 | 0.702 | 0.827 | 0.730 |
| per-step MLP, fine-tuned: cross-entropy + set size, learned threshold | last | 150 | 0.760 | 0.959 | 0.745 | 0.954 | 14.46 | 0.326 | 0.564 | 0.696 | 0.815 | 0.745 |
| per-step MLP, fine-tuned: cross-entropy + set size, in-batch quantile | best | 87 | 0.721 | 0.951 | 0.704 | 0.948 | 13.61 | 0.316 | 0.567 | 0.700 | 0.818 | 0.702 |
| per-step MLP, fine-tuned: cross-entropy + set size, in-batch quantile | last | 150 | 0.788 | 0.951 | 0.723 | 0.940 | 14.06 | 0.315 | 0.571 | 0.709 | 0.820 | 0.721 |
| per-step MLP, cross-entropy continued (control) | best | 88 | 0.753 | 0.952 | 0.710 | 0.949 | 13.78 | 0.327 | 0.568 | 0.708 | 0.828 | 0.708 |
| per-step MLP, cross-entropy continued (control) | last | 150 | 0.752 | 0.952 | 0.702 | 0.941 | 13.50 | 0.329 | 0.588 | 0.723 | 0.834 | 0.701 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, learned threshold | best | 87 | 0.716 | 0.951 | 0.709 | 0.944 | 13.59 | 0.340 | 0.599 | 0.728 | 0.844 | 0.709 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, learned threshold | last | 150 | 0.718 | 0.952 | 0.735 | 0.952 | 13.89 | 0.351 | 0.607 | 0.713 | 0.826 | 0.732 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, in-batch quantile | best | 56 | 0.696 | 0.952 | 0.727 | 0.953 | 13.79 | 0.345 | 0.614 | 0.746 | 0.846 | 0.725 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, in-batch quantile | last | 150 | 0.734 | 0.946 | 0.723 | 0.942 | 13.63 | 0.346 | 0.604 | 0.719 | 0.844 | 0.722 |
| 1-layer Transformer, cross-entropy continued (control) | best | 52 | 0.720 | 0.949 | 0.733 | 0.958 | 14.05 | 0.358 | 0.614 | 0.726 | 0.836 | 0.731 |
| 1-layer Transformer, cross-entropy continued (control) | last | 150 | 0.757 | 0.952 | 0.741 | 0.951 | 14.09 | 0.332 | 0.582 | 0.710 | 0.822 | 0.742 |

## α = 0.1, target coverage 0.9, qwen3_5_9b

| Run | Checkpoint | Epoch | Val rel. size | Val coverage | Test rel. size | Test coverage | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-probability (τ 0.5) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP, cross-entropy from scratch | best | 6 | 0.446 | 0.901 | 0.459 | 0.901 | 8.46 | 0.408 | 0.673 | 0.784 | 0.876 | 0.456 |
| per-step MLP, cross-entropy from scratch | last | 300 | 0.633 | 0.901 | 0.588 | 0.903 | 11.18 | 0.317 | 0.563 | 0.704 | 0.825 | 0.587 |
| 1-layer Transformer, cross-entropy from scratch | best | 4 | 0.422 | 0.901 | 0.450 | 0.887 | 8.30 | 0.404 | 0.673 | 0.788 | 0.869 | 0.456 |
| 1-layer Transformer, cross-entropy from scratch | last | 300 | 0.594 | 0.903 | 0.591 | 0.891 | 11.18 | 0.337 | 0.589 | 0.714 | 0.828 | 0.590 |
| linear probe, cross-entropy from scratch | best | 5 | 0.484 | 0.900 | 0.456 | 0.892 | 8.32 | 0.365 | 0.644 | 0.757 | 0.873 | 0.458 |
| linear probe, cross-entropy from scratch | last | 300 | 0.543 | 0.903 | 0.498 | 0.892 | 9.16 | 0.360 | 0.634 | 0.760 | 0.862 | 0.495 |
| per-step MLP, fine-tuned: cross-entropy + set size, learned threshold | best | 117 | 0.565 | 0.896 | 0.597 | 0.901 | 11.53 | 0.313 | 0.569 | 0.702 | 0.827 | 0.595 |
| per-step MLP, fine-tuned: cross-entropy + set size, learned threshold | last | 150 | 0.624 | 0.892 | 0.584 | 0.887 | 11.31 | 0.326 | 0.564 | 0.696 | 0.815 | 0.584 |
| per-step MLP, fine-tuned: cross-entropy + set size, in-batch quantile | best | 87 | 0.585 | 0.894 | 0.576 | 0.902 | 11.06 | 0.316 | 0.567 | 0.700 | 0.818 | 0.576 |
| per-step MLP, fine-tuned: cross-entropy + set size, in-batch quantile | last | 150 | 0.608 | 0.901 | 0.578 | 0.886 | 11.16 | 0.315 | 0.571 | 0.709 | 0.820 | 0.576 |
| per-step MLP, cross-entropy continued (control) | best | 88 | 0.576 | 0.901 | 0.560 | 0.883 | 10.79 | 0.327 | 0.568 | 0.708 | 0.828 | 0.559 |
| per-step MLP, cross-entropy continued (control) | last | 150 | 0.609 | 0.900 | 0.576 | 0.904 | 11.07 | 0.329 | 0.588 | 0.723 | 0.834 | 0.575 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, learned threshold | best | 87 | 0.573 | 0.904 | 0.548 | 0.885 | 10.40 | 0.340 | 0.599 | 0.728 | 0.844 | 0.548 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, learned threshold | last | 150 | 0.593 | 0.903 | 0.590 | 0.899 | 11.16 | 0.351 | 0.607 | 0.713 | 0.826 | 0.589 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, in-batch quantile | best | 56 | 0.561 | 0.908 | 0.552 | 0.886 | 10.45 | 0.345 | 0.614 | 0.746 | 0.846 | 0.553 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, in-batch quantile | last | 150 | 0.604 | 0.900 | 0.578 | 0.899 | 10.87 | 0.346 | 0.604 | 0.719 | 0.844 | 0.579 |
| 1-layer Transformer, cross-entropy continued (control) | best | 52 | 0.556 | 0.894 | 0.574 | 0.898 | 10.93 | 0.358 | 0.614 | 0.726 | 0.836 | 0.574 |
| 1-layer Transformer, cross-entropy continued (control) | last | 150 | 0.635 | 0.898 | 0.609 | 0.898 | 11.51 | 0.332 | 0.582 | 0.710 | 0.822 | 0.608 |

## α = 0.2, target coverage 0.8, qwen3_5_9b

| Run | Checkpoint | Epoch | Val rel. size | Val coverage | Test rel. size | Test coverage | Test size (steps) | Top-1 | Top-3 | Top-5 | Top-8 | Soft size, log-probability (τ 0.5) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| per-step MLP, cross-entropy from scratch | best | 6 | 0.280 | 0.800 | 0.275 | 0.804 | 4.99 | 0.408 | 0.673 | 0.784 | 0.876 | 0.296 |
| per-step MLP, cross-entropy from scratch | last | 300 | 0.417 | 0.801 | 0.407 | 0.796 | 7.64 | 0.317 | 0.563 | 0.704 | 0.825 | 0.408 |
| 1-layer Transformer, cross-entropy from scratch | best | 4 | 0.276 | 0.802 | 0.268 | 0.788 | 4.87 | 0.404 | 0.673 | 0.788 | 0.869 | 0.293 |
| 1-layer Transformer, cross-entropy from scratch | last | 300 | 0.413 | 0.802 | 0.398 | 0.789 | 7.47 | 0.337 | 0.589 | 0.714 | 0.828 | 0.399 |
| linear probe, cross-entropy from scratch | best | 5 | 0.300 | 0.803 | 0.289 | 0.783 | 5.24 | 0.365 | 0.644 | 0.757 | 0.873 | 0.312 |
| linear probe, cross-entropy from scratch | last | 300 | 0.333 | 0.809 | 0.309 | 0.792 | 5.62 | 0.360 | 0.634 | 0.760 | 0.862 | 0.321 |
| per-step MLP, fine-tuned: cross-entropy + set size, learned threshold | best | 117 | 0.394 | 0.803 | 0.397 | 0.803 | 7.51 | 0.313 | 0.569 | 0.702 | 0.827 | 0.397 |
| per-step MLP, fine-tuned: cross-entropy + set size, learned threshold | last | 150 | 0.423 | 0.809 | 0.408 | 0.798 | 7.73 | 0.326 | 0.564 | 0.696 | 0.815 | 0.407 |
| per-step MLP, fine-tuned: cross-entropy + set size, in-batch quantile | best | 87 | 0.401 | 0.800 | 0.392 | 0.794 | 7.36 | 0.316 | 0.567 | 0.700 | 0.818 | 0.393 |
| per-step MLP, fine-tuned: cross-entropy + set size, in-batch quantile | last | 150 | 0.401 | 0.800 | 0.406 | 0.803 | 7.66 | 0.315 | 0.571 | 0.709 | 0.820 | 0.406 |
| per-step MLP, cross-entropy continued (control) | best | 88 | 0.393 | 0.804 | 0.385 | 0.800 | 7.33 | 0.327 | 0.568 | 0.708 | 0.828 | 0.385 |
| per-step MLP, cross-entropy continued (control) | last | 150 | 0.409 | 0.797 | 0.394 | 0.810 | 7.48 | 0.329 | 0.588 | 0.723 | 0.834 | 0.394 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, learned threshold | best | 87 | 0.391 | 0.798 | 0.378 | 0.778 | 7.12 | 0.340 | 0.599 | 0.728 | 0.844 | 0.380 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, learned threshold | last | 150 | 0.410 | 0.801 | 0.402 | 0.791 | 7.51 | 0.351 | 0.607 | 0.713 | 0.826 | 0.403 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, in-batch quantile | best | 56 | 0.375 | 0.801 | 0.374 | 0.780 | 7.01 | 0.345 | 0.614 | 0.746 | 0.846 | 0.374 |
| 1-layer Transformer, fine-tuned: cross-entropy + set size, in-batch quantile | last | 150 | 0.422 | 0.800 | 0.409 | 0.803 | 7.61 | 0.346 | 0.604 | 0.719 | 0.844 | 0.409 |
| 1-layer Transformer, cross-entropy continued (control) | best | 52 | 0.383 | 0.806 | 0.362 | 0.787 | 6.82 | 0.358 | 0.614 | 0.726 | 0.836 | 0.363 |
| 1-layer Transformer, cross-entropy continued (control) | last | 150 | 0.438 | 0.798 | 0.412 | 0.801 | 7.68 | 0.332 | 0.582 | 0.710 | 0.822 | 0.411 |
