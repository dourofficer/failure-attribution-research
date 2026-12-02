# cp_regularisation

Cross-entropy from scratch for 200 epochs, seed 0, all 10,000 training traces, one run per strategy and scorer. Epochs count from 1. The *last window* is the last 50 epochs. Validation numbers are the per-epoch values of training (two fixed halves of the validation split for set size and top-1; the validation loss is the mean classification loss with the model in evaluation mode). *Drop* = peak validation top-1 − its last-window mean; *rise* = last-window mean of the validation relative set size − its minimum; *gap* = validation loss − training loss. Test: the checkpoint of highest validation top-1 (*best*, ties: the earliest epoch) and the last epoch, calibrated on the calibration split at each α, evaluated on the test split.

**Ranking rule.** Within each scorer, strategies are ordered by the rise of the validation relative set size at α = 0.1 from its minimum to its last-window mean, smallest first (ties: the smaller last-window standard deviation). The last-window standard deviation is given beside it.

## per-step MLP, qwen3_5_9b: ranking

| Rank | Strategy | Val set size α = 0.1: rise, minimum → last-window mean | Last-window std | Minimum (epoch) | Last-window mean | Last epoch | Val top-1: peak (epoch) | Val top-1: drop, peak → last-window mean | Test rel. size α = 0.1, best top-1 ckpt | Test rel. size α = 0.1, last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | input dropout 0.5 | +0.042 | 0.007 | 0.435 (32) | 0.477 | 0.483 | 0.415 (37) | +0.025 | 0.446 | 0.472 |
| 2 | weight decay 0.5 + input dropout 0.3 | +0.076 | 0.012 | 0.436 (26) | 0.512 | 0.545 | 0.416 (15) | +0.047 | 0.432 | 0.503 |
| 3 | input dropout 0.3 | +0.082 | 0.016 | 0.444 (9) | 0.526 | 0.534 | 0.419 (15) | +0.046 | 0.432 | 0.528 |
| 4 | input dropout 0.3 + cosine decay | +0.093 | 0.005 | 0.444 (9) | 0.537 | 0.539 | 0.418 (15) | +0.039 | 0.432 | 0.532 |
| 5 | weight decay 0.5 + input dropout 0.3 + cosine decay | +0.100 | 0.009 | 0.437 (26) | 0.537 | 0.547 | 0.417 (15) | +0.057 | 0.432 | 0.529 |
| 6 | input noise 0.3 | +0.126 | 0.013 | 0.442 (4) | 0.568 | 0.546 | 0.417 (4) | +0.050 | 0.475 | 0.581 |
| 7 | current: weight decay 0.1, constant rate | +0.170 | 0.011 | 0.446 (6) | 0.616 | 0.629 | 0.416 (7) | +0.073 | 0.460 | 0.611 |
| 8 | cosine decay | +0.171 | 0.004 | 0.446 (6) | 0.617 | 0.615 | 0.416 (7) | +0.077 | 0.460 | 0.604 |
| 9 | weight decay 0.5 | +0.179 | 0.018 | 0.450 (4) | 0.629 | 0.643 | 0.410 (7) | +0.068 | 0.461 | 0.619 |
| 10 | weight decay 1.0 | +0.192 | 0.017 | 0.448 (4) | 0.640 | 0.640 | 0.409 (4) | +0.072 | 0.471 | 0.612 |

### per-step MLP, qwen3_5_9b: validation top-1

| Strategy | Peak | Peak epoch | Last epoch | Last-window mean | Last-window std | Drop, peak → last-window mean |
| --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 0.416 | 7 | 0.352 | 0.343 | 0.009 | +0.073 |
| weight decay 0.5 | 0.410 | 7 | 0.331 | 0.342 | 0.010 | +0.068 |
| weight decay 1.0 | 0.409 | 4 | 0.350 | 0.337 | 0.011 | +0.072 |
| input dropout 0.3 | 0.419 | 15 | 0.380 | 0.373 | 0.006 | +0.046 |
| input dropout 0.5 | 0.415 | 37 | 0.386 | 0.390 | 0.009 | +0.025 |
| input noise 0.3 | 0.417 | 4 | 0.365 | 0.367 | 0.008 | +0.050 |
| weight decay 0.5 + input dropout 0.3 | 0.416 | 15 | 0.374 | 0.369 | 0.007 | +0.047 |
| cosine decay | 0.416 | 7 | 0.341 | 0.339 | 0.003 | +0.077 |
| input dropout 0.3 + cosine decay | 0.418 | 15 | 0.380 | 0.379 | 0.003 | +0.039 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 0.417 | 15 | 0.357 | 0.360 | 0.005 | +0.057 |

### per-step MLP, qwen3_5_9b: validation relative set size at α = 0.05

| Strategy | Minimum | Minimum epoch | Last epoch | Last-window mean | Last-window std | Rise, minimum → last-window mean |
| --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 0.593 | 3 | 0.750 | 0.753 | 0.012 | +0.160 |
| weight decay 0.5 | 0.590 | 3 | 0.771 | 0.772 | 0.016 | +0.181 |
| weight decay 1.0 | 0.587 | 3 | 0.793 | 0.781 | 0.018 | +0.193 |
| input dropout 0.3 | 0.576 | 13 | 0.694 | 0.661 | 0.013 | +0.086 |
| input dropout 0.5 | 0.576 | 13 | 0.616 | 0.619 | 0.012 | +0.043 |
| input noise 0.3 | 0.589 | 12 | 0.709 | 0.710 | 0.015 | +0.121 |
| weight decay 0.5 + input dropout 0.3 | 0.572 | 24 | 0.654 | 0.666 | 0.016 | +0.093 |
| cosine decay | 0.593 | 3 | 0.735 | 0.739 | 0.007 | +0.146 |
| input dropout 0.3 + cosine decay | 0.576 | 13 | 0.657 | 0.662 | 0.008 | +0.086 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 0.573 | 24 | 0.703 | 0.697 | 0.009 | +0.125 |

### per-step MLP, qwen3_5_9b: validation relative set size at α = 0.1

| Strategy | Minimum | Minimum epoch | Last epoch | Last-window mean | Last-window std | Rise, minimum → last-window mean |
| --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 0.446 | 6 | 0.629 | 0.616 | 0.011 | +0.170 |
| weight decay 0.5 | 0.450 | 4 | 0.643 | 0.629 | 0.018 | +0.179 |
| weight decay 1.0 | 0.448 | 4 | 0.640 | 0.640 | 0.017 | +0.192 |
| input dropout 0.3 | 0.444 | 9 | 0.534 | 0.526 | 0.016 | +0.082 |
| input dropout 0.5 | 0.435 | 32 | 0.483 | 0.477 | 0.007 | +0.042 |
| input noise 0.3 | 0.442 | 4 | 0.546 | 0.568 | 0.013 | +0.126 |
| weight decay 0.5 + input dropout 0.3 | 0.436 | 26 | 0.545 | 0.512 | 0.012 | +0.076 |
| cosine decay | 0.446 | 6 | 0.615 | 0.617 | 0.004 | +0.171 |
| input dropout 0.3 + cosine decay | 0.444 | 9 | 0.539 | 0.537 | 0.005 | +0.093 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 0.437 | 26 | 0.547 | 0.537 | 0.009 | +0.100 |

### per-step MLP, qwen3_5_9b: validation relative set size at α = 0.2

| Strategy | Minimum | Minimum epoch | Last epoch | Last-window mean | Last-window std | Rise, minimum → last-window mean |
| --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 0.265 | 4 | 0.415 | 0.422 | 0.010 | +0.157 |
| weight decay 0.5 | 0.265 | 4 | 0.409 | 0.416 | 0.012 | +0.150 |
| weight decay 1.0 | 0.267 | 4 | 0.421 | 0.422 | 0.015 | +0.155 |
| input dropout 0.3 | 0.267 | 11 | 0.328 | 0.339 | 0.010 | +0.072 |
| input dropout 0.5 | 0.263 | 24 | 0.302 | 0.300 | 0.007 | +0.037 |
| input noise 0.3 | 0.264 | 7 | 0.367 | 0.380 | 0.012 | +0.115 |
| weight decay 0.5 + input dropout 0.3 | 0.266 | 9 | 0.314 | 0.323 | 0.010 | +0.056 |
| cosine decay | 0.265 | 4 | 0.429 | 0.431 | 0.003 | +0.166 |
| input dropout 0.3 + cosine decay | 0.267 | 11 | 0.352 | 0.349 | 0.005 | +0.082 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 0.266 | 9 | 0.365 | 0.360 | 0.006 | +0.094 |

### per-step MLP, qwen3_5_9b: training and validation classification loss

| Strategy | Best top-1 epoch | Train loss there | Val loss there | Gap there | Train loss, last-window mean (std) | Val loss, last-window mean (std) | Gap, last-window mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 7 | 1.7017 | 2.0072 | 0.3055 | 0.0782 (0.0395) | 5.8070 (0.2229) | 5.7289 |
| weight decay 0.5 | 7 | 1.7088 | 2.0065 | 0.2977 | 0.1753 (0.1137) | 4.1879 (0.1903) | 4.0126 |
| weight decay 1.0 | 4 | 1.8863 | 1.9639 | 0.0776 | 0.3240 (0.1614) | 3.5595 (0.1870) | 3.2355 |
| input dropout 0.3 | 15 | 1.7395 | 1.9879 | 0.2484 | 0.6976 (0.0236) | 3.0667 (0.0542) | 2.3691 |
| input dropout 0.5 | 37 | 1.6857 | 2.0210 | 0.3353 | 1.2329 (0.0234) | 2.3722 (0.0289) | 1.1393 |
| input noise 0.3 | 4 | 1.9205 | 1.9726 | 0.0521 | 0.2739 (0.0349) | 4.2316 (0.1272) | 3.9578 |
| weight decay 0.5 + input dropout 0.3 | 15 | 1.7656 | 1.9664 | 0.2008 | 0.9899 (0.0252) | 2.5600 (0.0407) | 1.5701 |
| cosine decay | 7 | 1.7016 | 2.0072 | 0.3055 | 0.0057 (0.0016) | 6.5409 (0.0258) | 6.5352 |
| input dropout 0.3 + cosine decay | 15 | 1.7391 | 1.9879 | 0.2488 | 0.6191 (0.0158) | 3.2148 (0.0288) | 2.5957 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 15 | 1.7651 | 1.9663 | 0.2013 | 0.5209 (0.0438) | 3.3682 (0.0791) | 2.8473 |

### per-step MLP, qwen3_5_9b: test, best top-1 checkpoint and last epoch

| Strategy | rel. size, α = 0.05, best | coverage, α = 0.05, best | rel. size, α = 0.05, last | coverage, α = 0.05, last | rel. size, α = 0.1, best | coverage, α = 0.1, best | rel. size, α = 0.1, last | coverage, α = 0.1, last | rel. size, α = 0.2, best | coverage, α = 0.2, best | rel. size, α = 0.2, last | coverage, α = 0.2, last | Top-1, best | Top-1, last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 0.571 | 0.938 | 0.732 | 0.949 | 0.460 | 0.896 | 0.611 | 0.901 | 0.275 | 0.795 | 0.407 | 0.794 | 0.395 | 0.321 |
| weight decay 0.5 | 0.568 | 0.936 | 0.747 | 0.940 | 0.461 | 0.895 | 0.619 | 0.898 | 0.278 | 0.793 | 0.433 | 0.801 | 0.392 | 0.327 |
| weight decay 1.0 | 0.594 | 0.947 | 0.747 | 0.943 | 0.471 | 0.896 | 0.612 | 0.881 | 0.266 | 0.776 | 0.407 | 0.785 | 0.414 | 0.322 |
| input dropout 0.3 | 0.570 | 0.944 | 0.641 | 0.933 | 0.432 | 0.882 | 0.528 | 0.896 | 0.270 | 0.795 | 0.355 | 0.794 | 0.393 | 0.360 |
| input dropout 0.5 | 0.580 | 0.937 | 0.641 | 0.952 | 0.446 | 0.894 | 0.472 | 0.894 | 0.283 | 0.794 | 0.310 | 0.789 | 0.394 | 0.392 |
| input noise 0.3 | 0.599 | 0.945 | 0.702 | 0.941 | 0.475 | 0.903 | 0.581 | 0.906 | 0.266 | 0.775 | 0.408 | 0.817 | 0.407 | 0.334 |
| weight decay 0.5 + input dropout 0.3 | 0.557 | 0.937 | 0.632 | 0.944 | 0.432 | 0.888 | 0.503 | 0.891 | 0.277 | 0.797 | 0.322 | 0.800 | 0.401 | 0.369 |
| cosine decay | 0.571 | 0.938 | 0.748 | 0.955 | 0.460 | 0.896 | 0.604 | 0.903 | 0.275 | 0.795 | 0.408 | 0.788 | 0.395 | 0.306 |
| input dropout 0.3 + cosine decay | 0.569 | 0.944 | 0.655 | 0.947 | 0.432 | 0.883 | 0.532 | 0.897 | 0.271 | 0.796 | 0.347 | 0.792 | 0.394 | 0.355 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 0.558 | 0.937 | 0.679 | 0.944 | 0.432 | 0.888 | 0.529 | 0.897 | 0.277 | 0.797 | 0.369 | 0.810 | 0.400 | 0.355 |

## 1-layer Transformer, qwen3_5_9b: ranking

| Rank | Strategy | Val set size α = 0.1: rise, minimum → last-window mean | Last-window std | Minimum (epoch) | Last-window mean | Last epoch | Val top-1: peak (epoch) | Val top-1: drop, peak → last-window mean | Test rel. size α = 0.1, best top-1 ckpt | Test rel. size α = 0.1, last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | weight decay 0.5 + input dropout 0.3 | +0.053 | 0.017 | 0.443 (10) | 0.496 | 0.496 | 0.437 (15) | +0.065 | 0.418 | 0.488 |
| 2 | weight decay 0.5 + input dropout 0.3 + cosine decay | +0.064 | 0.004 | 0.442 (16) | 0.507 | 0.507 | 0.437 (15) | +0.057 | 0.418 | 0.517 |
| 3 | input dropout 0.3 + cosine decay | +0.066 | 0.007 | 0.445 (9) | 0.511 | 0.517 | 0.436 (15) | +0.066 | 0.440 | 0.495 |
| 4 | input dropout 0.3 | +0.066 | 0.012 | 0.445 (9) | 0.511 | 0.501 | 0.437 (15) | +0.078 | 0.441 | 0.494 |
| 5 | input dropout 0.5 | +0.072 | 0.010 | 0.424 (9) | 0.497 | 0.515 | 0.434 (10) | +0.065 | 0.417 | 0.501 |
| 6 | input noise 0.3 | +0.103 | 0.014 | 0.446 (3) | 0.549 | 0.566 | 0.429 (9) | +0.072 | 0.410 | 0.564 |
| 7 | current: weight decay 0.1, constant rate | +0.174 | 0.013 | 0.422 (4) | 0.596 | 0.594 | 0.422 (7) | +0.073 | 0.450 | 0.615 |
| 8 | cosine decay | +0.194 | 0.008 | 0.422 (4) | 0.616 | 0.615 | 0.422 (7) | +0.067 | 0.450 | 0.621 |
| 9 | weight decay 0.5 | +0.209 | 0.028 | 0.428 (4) | 0.637 | 0.681 | 0.426 (7) | +0.075 | 0.443 | 0.666 |
| 10 | weight decay 1.0 | +0.220 | 0.033 | 0.435 (4) | 0.655 | 0.671 | 0.434 (7) | +0.103 | 0.448 | 0.677 |

### 1-layer Transformer, qwen3_5_9b: validation top-1

| Strategy | Peak | Peak epoch | Last epoch | Last-window mean | Last-window std | Drop, peak → last-window mean |
| --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 0.422 | 7 | 0.343 | 0.349 | 0.009 | +0.073 |
| weight decay 0.5 | 0.426 | 7 | 0.345 | 0.351 | 0.013 | +0.075 |
| weight decay 1.0 | 0.434 | 7 | 0.307 | 0.331 | 0.016 | +0.103 |
| input dropout 0.3 | 0.437 | 15 | 0.358 | 0.359 | 0.008 | +0.078 |
| input dropout 0.5 | 0.434 | 10 | 0.365 | 0.369 | 0.008 | +0.065 |
| input noise 0.3 | 0.429 | 9 | 0.348 | 0.357 | 0.010 | +0.072 |
| weight decay 0.5 + input dropout 0.3 | 0.437 | 15 | 0.368 | 0.372 | 0.010 | +0.065 |
| cosine decay | 0.422 | 7 | 0.354 | 0.355 | 0.003 | +0.067 |
| input dropout 0.3 + cosine decay | 0.436 | 15 | 0.373 | 0.370 | 0.003 | +0.066 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 0.437 | 15 | 0.383 | 0.380 | 0.004 | +0.057 |

### 1-layer Transformer, qwen3_5_9b: validation relative set size at α = 0.05

| Strategy | Minimum | Minimum epoch | Last epoch | Last-window mean | Last-window std | Rise, minimum → last-window mean |
| --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 0.578 | 3 | 0.731 | 0.723 | 0.014 | +0.146 |
| weight decay 0.5 | 0.584 | 3 | 0.811 | 0.774 | 0.026 | +0.191 |
| weight decay 1.0 | 0.588 | 7 | 0.807 | 0.790 | 0.024 | +0.202 |
| input dropout 0.3 | 0.561 | 12 | 0.659 | 0.648 | 0.014 | +0.087 |
| input dropout 0.5 | 0.546 | 14 | 0.623 | 0.635 | 0.013 | +0.089 |
| input noise 0.3 | 0.575 | 6 | 0.685 | 0.687 | 0.016 | +0.113 |
| weight decay 0.5 + input dropout 0.3 | 0.559 | 12 | 0.639 | 0.630 | 0.018 | +0.071 |
| cosine decay | 0.578 | 3 | 0.747 | 0.749 | 0.004 | +0.172 |
| input dropout 0.3 + cosine decay | 0.561 | 12 | 0.654 | 0.649 | 0.006 | +0.088 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 0.560 | 12 | 0.645 | 0.640 | 0.007 | +0.081 |

### 1-layer Transformer, qwen3_5_9b: validation relative set size at α = 0.1

| Strategy | Minimum | Minimum epoch | Last epoch | Last-window mean | Last-window std | Rise, minimum → last-window mean |
| --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 0.422 | 4 | 0.594 | 0.596 | 0.013 | +0.174 |
| weight decay 0.5 | 0.428 | 4 | 0.681 | 0.637 | 0.028 | +0.209 |
| weight decay 1.0 | 0.435 | 4 | 0.671 | 0.655 | 0.033 | +0.220 |
| input dropout 0.3 | 0.445 | 9 | 0.501 | 0.511 | 0.012 | +0.066 |
| input dropout 0.5 | 0.424 | 9 | 0.515 | 0.497 | 0.010 | +0.072 |
| input noise 0.3 | 0.446 | 3 | 0.566 | 0.549 | 0.014 | +0.103 |
| weight decay 0.5 + input dropout 0.3 | 0.443 | 10 | 0.496 | 0.496 | 0.017 | +0.053 |
| cosine decay | 0.422 | 4 | 0.615 | 0.616 | 0.008 | +0.194 |
| input dropout 0.3 + cosine decay | 0.445 | 9 | 0.517 | 0.511 | 0.007 | +0.066 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 0.442 | 16 | 0.507 | 0.507 | 0.004 | +0.064 |

### 1-layer Transformer, qwen3_5_9b: validation relative set size at α = 0.2

| Strategy | Minimum | Minimum epoch | Last epoch | Last-window mean | Last-window std | Rise, minimum → last-window mean |
| --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 0.271 | 2 | 0.404 | 0.406 | 0.016 | +0.135 |
| weight decay 0.5 | 0.270 | 2 | 0.470 | 0.439 | 0.027 | +0.169 |
| weight decay 1.0 | 0.271 | 2 | 0.463 | 0.447 | 0.036 | +0.176 |
| input dropout 0.3 | 0.261 | 10 | 0.351 | 0.339 | 0.009 | +0.078 |
| input dropout 0.5 | 0.263 | 4 | 0.344 | 0.326 | 0.008 | +0.063 |
| input noise 0.3 | 0.265 | 7 | 0.372 | 0.364 | 0.010 | +0.098 |
| weight decay 0.5 + input dropout 0.3 | 0.262 | 4 | 0.343 | 0.328 | 0.013 | +0.066 |
| cosine decay | 0.271 | 2 | 0.435 | 0.435 | 0.005 | +0.165 |
| input dropout 0.3 + cosine decay | 0.261 | 10 | 0.328 | 0.331 | 0.004 | +0.070 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 0.262 | 4 | 0.345 | 0.343 | 0.005 | +0.081 |

### 1-layer Transformer, qwen3_5_9b: training and validation classification loss

| Strategy | Best top-1 epoch | Train loss there | Val loss there | Gap there | Train loss, last-window mean (std) | Val loss, last-window mean (std) | Gap, last-window mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 7 | 1.5798 | 2.0383 | 0.4584 | 0.0693 (0.0353) | 5.2525 (0.1729) | 5.1832 |
| weight decay 0.5 | 7 | 1.5954 | 2.0284 | 0.4329 | 0.2121 (0.0800) | 4.4666 (0.2202) | 4.2545 |
| weight decay 1.0 | 7 | 1.6157 | 2.0172 | 0.4015 | 0.2986 (0.1002) | 4.2135 (0.2611) | 3.9149 |
| input dropout 0.3 | 15 | 1.5210 | 2.0388 | 0.5178 | 0.4081 (0.0219) | 3.5993 (0.0729) | 3.1911 |
| input dropout 0.5 | 10 | 1.8518 | 1.9192 | 0.0674 | 0.8027 (0.0213) | 2.9288 (0.0503) | 2.1261 |
| input noise 0.3 | 9 | 1.5547 | 2.0450 | 0.4903 | 0.1737 (0.0305) | 4.3351 (0.1157) | 4.1613 |
| weight decay 0.5 + input dropout 0.3 | 15 | 1.5784 | 1.9881 | 0.4096 | 0.8280 (0.0265) | 2.8667 (0.0617) | 2.0387 |
| cosine decay | 7 | 1.5797 | 2.0382 | 0.4585 | 0.0042 (0.0014) | 5.7674 (0.0192) | 5.7632 |
| input dropout 0.3 + cosine decay | 15 | 1.5203 | 2.0392 | 0.5188 | 0.2860 (0.0124) | 3.8348 (0.0256) | 3.5488 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 15 | 1.5777 | 1.9886 | 0.4110 | 0.4585 (0.0251) | 3.3516 (0.0387) | 2.8931 |

### 1-layer Transformer, qwen3_5_9b: test, best top-1 checkpoint and last epoch

| Strategy | rel. size, α = 0.05, best | coverage, α = 0.05, best | rel. size, α = 0.05, last | coverage, α = 0.05, last | rel. size, α = 0.1, best | coverage, α = 0.1, best | rel. size, α = 0.1, last | coverage, α = 0.1, last | rel. size, α = 0.2, best | coverage, α = 0.2, best | rel. size, α = 0.2, last | coverage, α = 0.2, last | Top-1, best | Top-1, last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current: weight decay 0.1, constant rate | 0.563 | 0.945 | 0.725 | 0.949 | 0.450 | 0.909 | 0.615 | 0.903 | 0.283 | 0.802 | 0.398 | 0.792 | 0.396 | 0.352 |
| weight decay 0.5 | 0.560 | 0.942 | 0.787 | 0.947 | 0.443 | 0.903 | 0.666 | 0.887 | 0.285 | 0.802 | 0.487 | 0.798 | 0.391 | 0.341 |
| weight decay 1.0 | 0.558 | 0.945 | 0.788 | 0.940 | 0.448 | 0.900 | 0.677 | 0.895 | 0.285 | 0.797 | 0.494 | 0.804 | 0.394 | 0.270 |
| input dropout 0.3 | 0.565 | 0.942 | 0.660 | 0.944 | 0.441 | 0.903 | 0.494 | 0.886 | 0.290 | 0.795 | 0.331 | 0.797 | 0.406 | 0.351 |
| input dropout 0.5 | 0.534 | 0.947 | 0.644 | 0.942 | 0.417 | 0.901 | 0.501 | 0.899 | 0.261 | 0.782 | 0.331 | 0.803 | 0.415 | 0.349 |
| input noise 0.3 | 0.530 | 0.932 | 0.705 | 0.937 | 0.410 | 0.891 | 0.564 | 0.891 | 0.271 | 0.793 | 0.384 | 0.800 | 0.403 | 0.340 |
| weight decay 0.5 + input dropout 0.3 | 0.551 | 0.944 | 0.646 | 0.940 | 0.418 | 0.888 | 0.488 | 0.896 | 0.284 | 0.792 | 0.315 | 0.774 | 0.416 | 0.355 |
| cosine decay | 0.563 | 0.945 | 0.742 | 0.962 | 0.450 | 0.909 | 0.621 | 0.912 | 0.283 | 0.801 | 0.418 | 0.808 | 0.397 | 0.348 |
| input dropout 0.3 + cosine decay | 0.567 | 0.942 | 0.642 | 0.933 | 0.440 | 0.902 | 0.495 | 0.891 | 0.290 | 0.794 | 0.340 | 0.796 | 0.406 | 0.369 |
| weight decay 0.5 + input dropout 0.3 + cosine decay | 0.555 | 0.944 | 0.668 | 0.950 | 0.418 | 0.888 | 0.517 | 0.896 | 0.284 | 0.794 | 0.323 | 0.781 | 0.415 | 0.372 |

## Figures

- `plots/curves_mlp.png`
- `plots/curves_transformer.png`
- `plots/set_size_other_alphas.png`
