# cp_regularisation

Cross-entropy from scratch for 12 epochs, seed 0, all 10,000 training traces, one run per strategy and scorer. Epochs count from 1. The *last window* is the last 5 epochs. Validation numbers are the per-epoch values of training (two fixed halves of the validation split for set size and top-1; the validation loss is the mean classification loss with the model in evaluation mode). *Drop* = peak validation top-1 − its last-window mean; *rise* = last-window mean of the validation relative set size − its minimum; *gap* = validation loss − training loss. Test: the checkpoint of highest validation top-1 (*best*, ties: the earliest epoch) and the last epoch, calibrated on the calibration split at each α, evaluated on the test split.

**Ranking rule.** Within each scorer, strategies are ordered by the rise of the validation relative set size at α = 0.1 from its minimum to its last-window mean, smallest first (ties: the smaller last-window standard deviation). The last-window standard deviation is given beside it.

## per-step MLP, qwen3_5_9b: ranking

| Rank | Strategy | Val set size α = 0.1: rise, minimum → last-window mean | Last-window std | Minimum (epoch) | Last-window mean | Last epoch | Val top-1: peak (epoch) | Val top-1: drop, peak → last-window mean | Test rel. size α = 0.1, best top-1 ckpt | Test rel. size α = 0.1, last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | current: weight decay 0.1, constant rate | +0.000 | 0.000 | 1.000 (1) | 1.000 | 1.000 | 0.438 (6) | +0.287 | 0.881 | 0.568 |
| 2 | weight decay 0.5 | +0.000 | 0.000 | 1.000 (1) | 1.000 | 1.000 | 0.438 (6) | +0.287 | 0.881 | 0.565 |
| 3 | weight decay 1.0 | +0.000 | 0.000 | 1.000 (1) | 1.000 | 1.000 | 0.438 (6) | +0.287 | 0.881 | 0.565 |
| 4 | input dropout 0.3 | +0.000 | 0.000 | 1.000 (1) | 1.000 | 1.000 | 0.312 (5) | +0.188 | 0.899 | 0.734 |
| 5 | input dropout 0.5 | +0.000 | 0.000 | 1.000 (1) | 1.000 | 1.000 | 0.250 (1) | +0.062 | 1.000 | 0.903 |
| 6 | input noise 0.3 | +0.000 | 0.000 | 1.000 (1) | 1.000 | 1.000 | 0.438 (6) | +0.300 | 0.852 | 0.879 |
| 7 | weight decay 0.5 + input dropout 0.3 | +0.000 | 0.000 | 1.000 (1) | 1.000 | 1.000 | 0.375 (6) | +0.250 | 0.881 | 0.707 |
| 8 | cosine decay | +0.000 | 0.000 | 1.000 (1) | 1.000 | 1.000 | 0.438 (6) | +0.200 | 0.877 | 0.819 |
| 9 | input dropout 0.3 + cosine decay | +0.000 | 0.000 | 1.000 (1) | 1.000 | 1.000 | 0.375 (6) | +0.163 | 0.881 | 0.823 |
| 10 | weight decay 0.5 + input dropout 0.3 + cosine decay | +0.000 | 0.000 | 1.000 (1) | 1.000 | 1.000 | 0.375 (6) | +0.150 | 0.881 | 0.827 |

### per-step MLP, qwen3_5_9b: validation top-1

| Strategy | Peak | Peak epoch | Last epoch | Last-window mean | Last-window std | Drop, peak → last-window mean |
| --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 0.438 | 6 | 0.125 | 0.150 | 0.050 | +0.287 |
| weight decay 0.5 | 0.438 | 6 | 0.125 | 0.150 | 0.050 | +0.287 |
| weight decay 1.0 | 0.438 | 6 | 0.125 | 0.150 | 0.050 | +0.287 |
| input dropout 0.3 | 0.312 | 5 | 0.062 | 0.125 | 0.068 | +0.188 |
| input dropout 0.5 | 0.250 | 1 | 0.125 | 0.188 | 0.040 | +0.062 |
| input noise 0.3 | 0.438 | 6 | 0.062 | 0.138 | 0.047 | +0.300 |
| weight decay 0.5 + input dropout 0.3 | 0.375 | 6 | 0.062 | 0.125 | 0.068 | +0.250 |
| cosine decay | 0.438 | 6 | 0.188 | 0.237 | 0.047 | +0.200 |
| input dropout 0.3 + cosine decay | 0.375 | 6 | 0.250 | 0.212 | 0.031 | +0.163 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 0.375 | 6 | 0.250 | 0.225 | 0.031 | +0.150 |

### per-step MLP, qwen3_5_9b: validation relative set size at α = 0.05

| Strategy | Minimum | Minimum epoch | Last epoch | Last-window mean | Last-window std | Rise, minimum → last-window mean |
| --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| weight decay 0.5 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| weight decay 1.0 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| input dropout 0.3 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| input dropout 0.5 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| input noise 0.3 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| weight decay 0.5 + input dropout 0.3 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| cosine decay | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| input dropout 0.3 + cosine decay | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |

### per-step MLP, qwen3_5_9b: validation relative set size at α = 0.1

| Strategy | Minimum | Minimum epoch | Last epoch | Last-window mean | Last-window std | Rise, minimum → last-window mean |
| --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| weight decay 0.5 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| weight decay 1.0 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| input dropout 0.3 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| input dropout 0.5 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| input noise 0.3 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| weight decay 0.5 + input dropout 0.3 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| cosine decay | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| input dropout 0.3 + cosine decay | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |

### per-step MLP, qwen3_5_9b: validation relative set size at α = 0.2

| Strategy | Minimum | Minimum epoch | Last epoch | Last-window mean | Last-window std | Rise, minimum → last-window mean |
| --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 0.565 | 3 | 0.802 | 0.737 | 0.048 | +0.172 |
| weight decay 0.5 | 0.579 | 3 | 0.801 | 0.731 | 0.050 | +0.151 |
| weight decay 1.0 | 0.580 | 3 | 0.798 | 0.720 | 0.055 | +0.140 |
| input dropout 0.3 | 0.600 | 4 | 0.918 | 0.842 | 0.051 | +0.242 |
| input dropout 0.5 | 0.542 | 4 | 0.913 | 0.867 | 0.032 | +0.325 |
| input noise 0.3 | 0.587 | 3 | 0.839 | 0.810 | 0.021 | +0.223 |
| weight decay 0.5 + input dropout 0.3 | 0.600 | 4 | 0.924 | 0.843 | 0.055 | +0.243 |
| cosine decay | 0.565 | 3 | 0.724 | 0.734 | 0.013 | +0.169 |
| input dropout 0.3 + cosine decay | 0.600 | 4 | 0.793 | 0.781 | 0.009 | +0.182 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 0.604 | 4 | 0.783 | 0.775 | 0.005 | +0.170 |

### per-step MLP, qwen3_5_9b: training and validation classification loss

| Strategy | Best top-1 epoch | Train loss there | Val loss there | Gap there | Train loss, last-window mean (std) | Val loss, last-window mean (std) | Gap, last-window mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 6 | 1.3021 | 2.4645 | 1.1624 | 0.1285 (0.1381) | 3.1281 (0.3532) | 2.9996 |
| weight decay 0.5 | 6 | 1.3266 | 2.4644 | 1.1378 | 0.1366 (0.1446) | 3.0887 (0.3358) | 2.9521 |
| weight decay 1.0 | 6 | 1.3575 | 2.4649 | 1.1074 | 0.1477 (0.1533) | 3.0414 (0.3150) | 2.8937 |
| input dropout 0.3 | 5 | 1.8840 | 2.4947 | 0.6108 | 0.1865 (0.1816) | 3.1781 (0.4051) | 2.9916 |
| input dropout 0.5 | 1 | 2.8643 | 2.8723 | 0.0081 | 0.2805 (0.2316) | 3.0095 (0.4636) | 2.7290 |
| input noise 0.3 | 6 | 1.4077 | 2.4337 | 1.0260 | 0.1524 (0.1577) | 2.9422 (0.2847) | 2.7898 |
| weight decay 0.5 + input dropout 0.3 | 6 | 1.4444 | 2.4362 | 0.9918 | 0.1947 (0.1884) | 3.1356 (0.3809) | 2.9409 |
| cosine decay | 6 | 1.4026 | 2.4662 | 1.0636 | 0.4670 (0.1205) | 2.5025 (0.0097) | 2.0355 |
| input dropout 0.3 + cosine decay | 6 | 1.5194 | 2.4501 | 0.9307 | 0.5558 (0.1673) | 2.5140 (0.0222) | 1.9583 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 6 | 1.5422 | 2.4531 | 0.9109 | 0.5785 (0.1689) | 2.5084 (0.0208) | 1.9299 |

### per-step MLP, qwen3_5_9b: test, best top-1 checkpoint and last epoch

| Strategy | rel. size, α = 0.05, best | coverage, α = 0.05, best | rel. size, α = 0.05, last | coverage, α = 0.05, last | rel. size, α = 0.1, best | coverage, α = 0.1, best | rel. size, α = 0.1, last | coverage, α = 0.1, last | rel. size, α = 0.2, best | coverage, α = 0.2, best | rel. size, α = 0.2, last | coverage, α = 0.2, last | Top-1, best | Top-1, last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 1.000 | 1.000 | 1.000 | 1.000 | 0.881 | 1.000 | 0.568 | 1.000 | 0.717 | 0.938 | 0.431 | 0.938 | 0.250 | 0.188 |
| weight decay 0.5 | 1.000 | 1.000 | 1.000 | 1.000 | 0.881 | 1.000 | 0.565 | 1.000 | 0.724 | 0.938 | 0.427 | 0.938 | 0.250 | 0.188 |
| weight decay 1.0 | 1.000 | 1.000 | 1.000 | 1.000 | 0.881 | 1.000 | 0.565 | 1.000 | 0.724 | 0.938 | 0.424 | 0.938 | 0.250 | 0.250 |
| input dropout 0.3 | 1.000 | 1.000 | 1.000 | 1.000 | 0.899 | 1.000 | 0.734 | 1.000 | 0.512 | 0.875 | 0.522 | 0.812 | 0.250 | 0.250 |
| input dropout 0.5 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.903 | 1.000 | 0.973 | 1.000 | 0.537 | 0.875 | 0.312 | 0.250 |
| input noise 0.3 | 1.000 | 1.000 | 1.000 | 1.000 | 0.852 | 1.000 | 0.879 | 1.000 | 0.732 | 1.000 | 0.468 | 0.750 | 0.250 | 0.312 |
| weight decay 0.5 + input dropout 0.3 | 1.000 | 1.000 | 1.000 | 1.000 | 0.881 | 1.000 | 0.707 | 1.000 | 0.784 | 1.000 | 0.510 | 0.812 | 0.312 | 0.250 |
| cosine decay | 1.000 | 1.000 | 1.000 | 1.000 | 0.877 | 1.000 | 0.819 | 1.000 | 0.726 | 0.938 | 0.540 | 0.938 | 0.250 | 0.188 |
| input dropout 0.3 + cosine decay | 1.000 | 1.000 | 1.000 | 1.000 | 0.881 | 1.000 | 0.823 | 1.000 | 0.753 | 1.000 | 0.668 | 1.000 | 0.250 | 0.312 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 1.000 | 1.000 | 1.000 | 1.000 | 0.881 | 1.000 | 0.827 | 1.000 | 0.753 | 1.000 | 0.671 | 1.000 | 0.250 | 0.312 |

## 1-layer Transformer, qwen3_5_9b: ranking

| Rank | Strategy | Val set size α = 0.1: rise, minimum → last-window mean | Last-window std | Minimum (epoch) | Last-window mean | Last epoch | Val top-1: peak (epoch) | Val top-1: drop, peak → last-window mean | Test rel. size α = 0.1, best top-1 ckpt | Test rel. size α = 0.1, last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | current: weight decay 0.1, constant rate | +0.000 | 0.000 | 1.000 (1) | 1.000 | 1.000 | 0.375 (3) | +0.237 | 0.801 | 0.776 |
| 2 | weight decay 0.5 | +0.000 | 0.000 | 1.000 (1) | 1.000 | 1.000 | 0.375 (3) | +0.237 | 0.801 | 0.773 |
| 3 | weight decay 1.0 | +0.000 | 0.000 | 1.000 (1) | 1.000 | 1.000 | 0.375 (3) | +0.237 | 0.801 | 0.773 |
| 4 | input dropout 0.3 | +0.000 | 0.000 | 1.000 (1) | 1.000 | 1.000 | 0.375 (2) | +0.250 | 0.879 | 0.800 |
| 5 | input dropout 0.5 | +0.000 | 0.000 | 1.000 (1) | 1.000 | 1.000 | 0.312 (1) | +0.150 | 0.920 | 0.824 |
| 6 | input noise 0.3 | +0.000 | 0.000 | 1.000 (1) | 1.000 | 1.000 | 0.312 (1) | +0.188 | 0.924 | 0.744 |
| 7 | weight decay 0.5 + input dropout 0.3 | +0.000 | 0.000 | 1.000 (1) | 1.000 | 1.000 | 0.375 (2) | +0.250 | 0.879 | 0.797 |
| 8 | cosine decay | +0.000 | 0.000 | 1.000 (1) | 1.000 | 1.000 | 0.375 (3) | +0.250 | 0.801 | 0.746 |
| 9 | input dropout 0.3 + cosine decay | +0.000 | 0.000 | 1.000 (1) | 1.000 | 1.000 | 0.375 (2) | +0.250 | 0.879 | 0.714 |
| 10 | weight decay 0.5 + input dropout 0.3 + cosine decay | +0.000 | 0.000 | 1.000 (1) | 1.000 | 1.000 | 0.375 (2) | +0.250 | 0.879 | 0.721 |

### 1-layer Transformer, qwen3_5_9b: validation top-1

| Strategy | Peak | Peak epoch | Last epoch | Last-window mean | Last-window std | Drop, peak → last-window mean |
| --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 0.375 | 3 | 0.125 | 0.138 | 0.025 | +0.237 |
| weight decay 0.5 | 0.375 | 3 | 0.125 | 0.138 | 0.025 | +0.237 |
| weight decay 1.0 | 0.375 | 3 | 0.125 | 0.138 | 0.025 | +0.237 |
| input dropout 0.3 | 0.375 | 2 | 0.125 | 0.125 | 0.000 | +0.250 |
| input dropout 0.5 | 0.312 | 1 | 0.188 | 0.163 | 0.031 | +0.150 |
| input noise 0.3 | 0.312 | 1 | 0.125 | 0.125 | 0.000 | +0.188 |
| weight decay 0.5 + input dropout 0.3 | 0.375 | 2 | 0.125 | 0.125 | 0.000 | +0.250 |
| cosine decay | 0.375 | 3 | 0.125 | 0.125 | 0.000 | +0.250 |
| input dropout 0.3 + cosine decay | 0.375 | 2 | 0.125 | 0.125 | 0.000 | +0.250 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 0.375 | 2 | 0.125 | 0.125 | 0.000 | +0.250 |

### 1-layer Transformer, qwen3_5_9b: validation relative set size at α = 0.05

| Strategy | Minimum | Minimum epoch | Last epoch | Last-window mean | Last-window std | Rise, minimum → last-window mean |
| --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| weight decay 0.5 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| weight decay 1.0 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| input dropout 0.3 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| input dropout 0.5 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| input noise 0.3 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| weight decay 0.5 + input dropout 0.3 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| cosine decay | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| input dropout 0.3 + cosine decay | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |

### 1-layer Transformer, qwen3_5_9b: validation relative set size at α = 0.1

| Strategy | Minimum | Minimum epoch | Last epoch | Last-window mean | Last-window std | Rise, minimum → last-window mean |
| --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| weight decay 0.5 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| weight decay 1.0 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| input dropout 0.3 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| input dropout 0.5 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| input noise 0.3 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| weight decay 0.5 + input dropout 0.3 | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| cosine decay | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| input dropout 0.3 + cosine decay | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 1.000 | 1 | 1.000 | 1.000 | 0.000 | +0.000 |

### 1-layer Transformer, qwen3_5_9b: validation relative set size at α = 0.2

| Strategy | Minimum | Minimum epoch | Last epoch | Last-window mean | Last-window std | Rise, minimum → last-window mean |
| --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 0.490 | 1 | 0.708 | 0.698 | 0.010 | +0.209 |
| weight decay 0.5 | 0.490 | 1 | 0.701 | 0.692 | 0.009 | +0.203 |
| weight decay 1.0 | 0.490 | 1 | 0.699 | 0.688 | 0.009 | +0.198 |
| input dropout 0.3 | 0.472 | 1 | 0.482 | 0.520 | 0.033 | +0.048 |
| input dropout 0.5 | 0.493 | 12 | 0.493 | 0.546 | 0.039 | +0.053 |
| input noise 0.3 | 0.522 | 1 | 0.666 | 0.660 | 0.005 | +0.138 |
| weight decay 0.5 + input dropout 0.3 | 0.467 | 12 | 0.467 | 0.514 | 0.038 | +0.047 |
| cosine decay | 0.490 | 1 | 0.739 | 0.738 | 0.002 | +0.248 |
| input dropout 0.3 + cosine decay | 0.472 | 1 | 0.616 | 0.622 | 0.009 | +0.150 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 0.472 | 1 | 0.612 | 0.621 | 0.007 | +0.148 |

### 1-layer Transformer, qwen3_5_9b: training and validation classification loss

| Strategy | Best top-1 epoch | Train loss there | Val loss there | Gap there | Train loss, last-window mean (std) | Val loss, last-window mean (std) | Gap, last-window mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 3 | 0.8584 | 2.2766 | 1.4182 | 0.0330 (0.0201) | 2.9363 (0.0712) | 2.9032 |
| weight decay 0.5 | 3 | 0.8621 | 2.2746 | 1.4125 | 0.0364 (0.0214) | 2.9057 (0.0633) | 2.8692 |
| weight decay 1.0 | 3 | 0.8668 | 2.2723 | 1.4054 | 0.0411 (0.0231) | 2.8698 (0.0544) | 2.8287 |
| input dropout 0.3 | 2 | 1.5828 | 2.1740 | 0.5912 | 0.0625 (0.0388) | 2.7108 (0.0343) | 2.6483 |
| input dropout 0.5 | 1 | 2.8830 | 2.3385 | -0.5446 | 0.1281 (0.0594) | 2.6351 (0.0746) | 2.5070 |
| input noise 0.3 | 1 | 2.8522 | 2.3667 | -0.4855 | 0.0416 (0.0271) | 3.0265 (0.0736) | 2.9850 |
| weight decay 0.5 + input dropout 0.3 | 2 | 1.5836 | 2.1738 | 0.5902 | 0.0676 (0.0406) | 2.6847 (0.0283) | 2.6171 |
| cosine decay | 3 | 0.8583 | 2.2759 | 1.4176 | 0.0857 (0.0151) | 2.6809 (0.0149) | 2.5953 |
| input dropout 0.3 + cosine decay | 2 | 1.5828 | 2.1740 | 0.5912 | 0.1471 (0.0252) | 2.5450 (0.0077) | 2.3978 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 2 | 1.5836 | 2.1738 | 0.5902 | 0.1547 (0.0258) | 2.5332 (0.0070) | 2.3785 |

### 1-layer Transformer, qwen3_5_9b: test, best top-1 checkpoint and last epoch

| Strategy | rel. size, α = 0.05, best | coverage, α = 0.05, best | rel. size, α = 0.05, last | coverage, α = 0.05, last | rel. size, α = 0.1, best | coverage, α = 0.1, best | rel. size, α = 0.1, last | coverage, α = 0.1, last | rel. size, α = 0.2, best | coverage, α = 0.2, best | rel. size, α = 0.2, last | coverage, α = 0.2, last | Top-1, best | Top-1, last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 1.000 | 1.000 | 1.000 | 1.000 | 0.801 | 1.000 | 0.776 | 1.000 | 0.708 | 1.000 | 0.627 | 0.938 | 0.250 | 0.250 |
| weight decay 0.5 | 1.000 | 1.000 | 1.000 | 1.000 | 0.801 | 1.000 | 0.773 | 1.000 | 0.708 | 1.000 | 0.631 | 0.938 | 0.250 | 0.250 |
| weight decay 1.0 | 1.000 | 1.000 | 1.000 | 1.000 | 0.801 | 1.000 | 0.773 | 1.000 | 0.708 | 1.000 | 0.639 | 0.938 | 0.250 | 0.250 |
| input dropout 0.3 | 1.000 | 1.000 | 1.000 | 1.000 | 0.879 | 1.000 | 0.800 | 1.000 | 0.505 | 0.812 | 0.569 | 0.938 | 0.312 | 0.188 |
| input dropout 0.5 | 1.000 | 1.000 | 1.000 | 1.000 | 0.920 | 1.000 | 0.824 | 1.000 | 0.490 | 0.812 | 0.573 | 0.938 | 0.250 | 0.188 |
| input noise 0.3 | 1.000 | 1.000 | 1.000 | 1.000 | 0.924 | 1.000 | 0.744 | 1.000 | 0.547 | 0.812 | 0.655 | 1.000 | 0.312 | 0.250 |
| weight decay 0.5 + input dropout 0.3 | 1.000 | 1.000 | 1.000 | 1.000 | 0.879 | 1.000 | 0.797 | 1.000 | 0.505 | 0.812 | 0.569 | 0.938 | 0.312 | 0.188 |
| cosine decay | 1.000 | 1.000 | 1.000 | 1.000 | 0.801 | 1.000 | 0.746 | 1.000 | 0.708 | 1.000 | 0.599 | 0.938 | 0.250 | 0.250 |
| input dropout 0.3 + cosine decay | 1.000 | 1.000 | 1.000 | 1.000 | 0.879 | 1.000 | 0.714 | 1.000 | 0.505 | 0.812 | 0.641 | 0.938 | 0.312 | 0.188 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 1.000 | 1.000 | 1.000 | 1.000 | 0.879 | 1.000 | 0.721 | 1.000 | 0.505 | 0.812 | 0.637 | 0.938 | 0.312 | 0.188 |

## Figures

- `plots/curves_mlp.png`
- `plots/curves_transformer.png`
- `plots/set_size_other_alphas.png`
