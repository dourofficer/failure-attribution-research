# cp_ce_recipe_grid

Cross-entropy from scratch, 72 runs of 500 epochs on the PRM800K first-error traces (seed 0, all training traces, standardised raw layer-24 activations of Qwen3.5-9B, width 64, internal dropout 0.3, batch 256, 2 warm-up epochs, AdamW). Epochs count from 1.

## Definitions

- Training loss: the mean training classification loss of each epoch. Change over the last 10% of epochs: mean of the last 10% of epochs against the mean of the 10% before (src/utils/cp_convergence.py); relative = |difference| / earlier mean, absolute = signed difference. For step decay, the same measure is also given over the epochs before the first drop of the rate only (its last 10% against the 10% before).
- Epochs of descent: the epoch, counted from 1, at which the 3-epoch centred running mean of the validation loss is lowest (the first and the last epoch average the two epochs available; ties: the earliest). It is the number of epochs of training before the smoothed validation loss reaches its minimum.
- Validation loss: mean over validation traces of −log π of the true step, model in evaluation mode, after every epoch. Its minimum (raw, not smoothed) is the lowest-validation-loss checkpoint; gap = value at the last epoch − minimum.
- Pass: the relative change of the training loss over the last 10% of epochs is below 1%, and the validation loss has at least 10 epochs of descent. Passing recipes are ranked per scorer by the validation loss at its minimum, then by the gap.
- Validation relative set size: calibrated at α on one fixed half of the validation split and measured on the other, both ways, averaged (as logged by the trainer).
- Test: calibrated on the calibration split at α, evaluated on the test split.
- Top-k: share of test traces whose true step is among the k highest-scored steps (ties count in its favour).
- *Coverage 95% interval*: percentile interval of test coverage over 1,000 bootstrap resamples of the test problems (seed 0; each resample draws as many problems as the test split has, with replacement, and keeps all their traces); the threshold calibrated on the calibration split is held fixed, so the interval is the spread due to the test problems only.

## per-step MLP: passing recipes, ranked (5 of 36 pass)

| Rank | Peak learning rate | Schedule | Weight decay | Input dropout | Val. loss min | at epoch | Gap last − min | Epochs of descent | Train-loss change, last 10% (rel. / abs.) | Val. top-1 at min | Val. rel. size α = 0.1 at min | Test rel. size α = 0.1 at min (coverage) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 1.8054 | 14 | +0.8713 | 17 | 0.48% / -0.0041 | 0.422 | 0.400 | 0.394 (0.900) |
| 2 | 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 1.8057 | 17 | +0.9545 | 17 | 0.71% / -0.0055 | 0.418 | 0.396 | 0.389 (0.899) |
| 3 | 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 1.8063 | 12 | +0.9557 | 13 | 0.44% / -0.0034 | 0.423 | 0.397 | 0.399 (0.904) |
| 4 | 3e-4 | constant rate | 0.5 | 0.3 | 1.8085 | 12 | +0.5475 | 11 | 0.41% / -0.0043 | 0.422 | 0.398 | 0.403 (0.905) |
| 5 | 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 1.8085 | 12 | +0.9525 | 11 | 0.76% / -0.0054 | 0.422 | 0.398 | 0.403 (0.905) |

## 1-layer Transformer: passing recipes, ranked (6 of 36 pass)

| Rank | Peak learning rate | Schedule | Weight decay | Input dropout | Val. loss min | at epoch | Gap last − min | Epochs of descent | Train-loss change, last 10% (rel. / abs.) | Val. top-1 at min | Val. rel. size α = 0.1 at min | Test rel. size α = 0.1 at min (coverage) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 3e-4 | constant rate | 0.5 | 0.3 | 1.7948 | 9 | +0.8204 | 10 | 0.94% / -0.0081 | 0.424 | 0.396 | 0.379 (0.897) |
| 2 | 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 1.7948 | 9 | +1.1812 | 10 | 0.87% / -0.0056 | 0.424 | 0.396 | 0.379 (0.897) |
| 3 | 1e-4 | constant rate | 0.5 | 0.3 | 1.8068 | 17 | +0.6993 | 21 | 0.69% / -0.0058 | 0.420 | 0.399 | 0.385 (0.898) |
| 4 | 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 1.8068 | 17 | +0.8529 | 21 | 0.38% / -0.0026 | 0.420 | 0.399 | 0.385 (0.898) |
| 5 | 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 1.8068 | 17 | +0.9229 | 21 | 0.24% / -0.0016 | 0.419 | 0.400 | 0.381 (0.898) |
| 6 | 1e-4 | cosine decay to zero | 0.1 | 0.3 | 1.8068 | 17 | +0.9512 | 21 | 0.99% / -0.0066 | 0.419 | 0.400 | 0.381 (0.898) |

## per-step MLP: all runs, training and validation loss

| Peak learning rate | Schedule | Weight decay | Input dropout | Train-loss change, last 10% (rel. / abs.) | Same, before the first drop | Val. loss min | at epoch | Val. loss last | Gap last − min | Epochs of descent | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-3 | constant rate | 0.1 | 0 | 3.56% / -0.0045 | no drop | 1.8262 | 4 | 5.0983 | +3.2721 | 5 | fail: training loss still moving; validation loss descends 5 < 10 epochs |
| 1e-3 | constant rate | 0.1 | 0.3 | 1.07% / -0.0099 | no drop | 1.8126 | 6 | 2.3736 | +0.5611 | 9 | fail: training loss still moving; validation loss descends 9 < 10 epochs |
| 1e-3 | constant rate | 0.5 | 0 | 0.61% / +0.0025 | no drop | 1.8281 | 4 | 3.1790 | +1.3509 | 5 | fail: validation loss descends 5 < 10 epochs |
| 1e-3 | constant rate | 0.5 | 0.3 | 0.16% / -0.0022 | no drop | 1.8155 | 9 | 2.0459 | +0.2304 | 9 | fail: validation loss descends 9 < 10 epochs |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | 13.24% / -0.0006 | 4.32% / -0.0066 (epochs 1–250) | 1.8262 | 4 | 6.6706 | +4.8444 | 5 | fail: training loss still moving; validation loss descends 5 < 10 epochs |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 0.79% / -0.0055 | 1.68% / -0.0168 (epochs 1–250) | 1.8126 | 6 | 2.7015 | +0.8889 | 9 | fail: validation loss descends 9 < 10 epochs |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | 35.77% / -0.0007 | 1.58% / -0.0066 (epochs 1–250) | 1.8281 | 4 | 5.3332 | +3.5052 | 5 | fail: training loss still moving; validation loss descends 5 < 10 epochs |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 1.73% / -0.0128 | 0.09% / -0.0013 (epochs 1–250) | 1.8155 | 9 | 2.9166 | +1.1011 | 9 | fail: training loss still moving; validation loss descends 9 < 10 epochs |
| 1e-3 | cosine decay to zero | 0.1 | 0 | 51.63% / -0.0030 | no drop | 1.8262 | 4 | 6.7504 | +4.9242 | 5 | fail: training loss still moving; validation loss descends 5 < 10 epochs |
| 1e-3 | cosine decay to zero | 0.1 | 0.3 | 3.18% / -0.0217 | no drop | 1.8126 | 6 | 2.7490 | +0.9364 | 9 | fail: training loss still moving; validation loss descends 9 < 10 epochs |
| 1e-3 | cosine decay to zero | 0.5 | 0 | 79.51% / -0.0053 | no drop | 1.8280 | 4 | 5.0112 | +3.1832 | 5 | fail: training loss still moving; validation loss descends 5 < 10 epochs |
| 1e-3 | cosine decay to zero | 0.5 | 0.3 | 9.48% / -0.0728 | no drop | 1.8155 | 9 | 2.7843 | +0.9688 | 9 | fail: training loss still moving; validation loss descends 9 < 10 epochs |
| 3e-4 | constant rate | 0.1 | 0 | 5.64% / -0.0033 | no drop | 1.8283 | 6 | 5.8989 | +4.0706 | 5 | fail: training loss still moving; validation loss descends 5 < 10 epochs |
| 3e-4 | constant rate | 0.1 | 0.3 | 2.11% / -0.0180 | no drop | 1.8063 | 12 | 2.5659 | +0.7596 | 13 | fail: training loss still moving |
| 3e-4 | constant rate | 0.5 | 0 | 1.59% / -0.0021 | no drop | 1.8287 | 6 | 4.2506 | +2.4219 | 5 | fail: training loss still moving; validation loss descends 5 < 10 epochs |
| 3e-4 | constant rate | 0.5 | 0.3 | 0.41% / -0.0043 | no drop | 1.8085 | 12 | 2.3560 | +0.5475 | 11 | **pass** |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | 14.39% / -0.0004 | 8.52% / -0.0074 (epochs 1–250) | 1.8283 | 6 | 6.8868 | +5.0585 | 5 | fail: training loss still moving; validation loss descends 5 < 10 epochs |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 0.44% / -0.0034 | 2.62% / -0.0255 (epochs 1–250) | 1.8063 | 12 | 2.7620 | +0.9557 | 13 | **pass** |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | 23.98% / -0.0002 | 6.69% / -0.0098 (epochs 1–250) | 1.8287 | 6 | 5.4805 | +3.6518 | 5 | fail: training loss still moving; validation loss descends 5 < 10 epochs |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 0.76% / -0.0054 | 0.93% / -0.0101 (epochs 1–250) | 1.8085 | 12 | 2.7610 | +0.9525 | 11 | **pass** |
| 3e-4 | cosine decay to zero | 0.1 | 0 | 40.63% / -0.0015 | no drop | 1.8283 | 6 | 6.9900 | +5.1617 | 5 | fail: training loss still moving; validation loss descends 5 < 10 epochs |
| 3e-4 | cosine decay to zero | 0.1 | 0.3 | 1.60% / -0.0122 | no drop | 1.8063 | 12 | 2.8110 | +1.0047 | 13 | fail: training loss still moving |
| 3e-4 | cosine decay to zero | 0.5 | 0 | 68.67% / -0.0012 | no drop | 1.8287 | 6 | 5.3619 | +3.5332 | 5 | fail: training loss still moving; validation loss descends 5 < 10 epochs |
| 3e-4 | cosine decay to zero | 0.5 | 0.3 | 4.16% / -0.0296 | no drop | 1.8085 | 12 | 2.7577 | +0.9492 | 11 | fail: training loss still moving |
| 1e-4 | constant rate | 0.1 | 0 | 1.97% / -0.0006 | no drop | 1.8175 | 6 | 6.2933 | +4.4758 | 6 | fail: training loss still moving; validation loss descends 6 < 10 epochs |
| 1e-4 | constant rate | 0.1 | 0.3 | 2.59% / -0.0220 | no drop | 1.8054 | 14 | 2.7053 | +0.8998 | 17 | fail: training loss still moving |
| 1e-4 | constant rate | 0.5 | 0 | 15.03% / -0.0079 | no drop | 1.8176 | 6 | 4.9252 | +3.1076 | 7 | fail: training loss still moving; validation loss descends 7 < 10 epochs |
| 1e-4 | constant rate | 0.5 | 0.3 | 1.40% / -0.0127 | no drop | 1.8057 | 17 | 2.5296 | +0.7238 | 17 | fail: training loss still moving |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | 11.38% / -0.0001 | 8.11% / -0.0046 (epochs 1–250) | 1.8175 | 6 | 6.6710 | +4.8535 | 6 | fail: training loss still moving; validation loss descends 6 < 10 epochs |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 0.48% / -0.0041 | 3.68% / -0.0378 (epochs 1–250) | 1.8054 | 14 | 2.6768 | +0.8713 | 17 | **pass** |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | 16.15% / -0.0001 | 10.31% / -0.0069 (epochs 1–250) | 1.8176 | 6 | 5.8183 | +4.0007 | 7 | fail: training loss still moving; validation loss descends 7 < 10 epochs |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 0.71% / -0.0055 | 2.56% / -0.0258 (epochs 1–250) | 1.8057 | 17 | 2.7603 | +0.9545 | 17 | **pass** |
| 1e-4 | cosine decay to zero | 0.1 | 0 | 37.61% / -0.0005 | no drop | 1.8175 | 6 | 6.9204 | +5.1030 | 6 | fail: training loss still moving; validation loss descends 6 < 10 epochs |
| 1e-4 | cosine decay to zero | 0.1 | 0.3 | 1.21% / -0.0102 | no drop | 1.8054 | 14 | 2.7164 | +0.9109 | 17 | fail: training loss still moving |
| 1e-4 | cosine decay to zero | 0.5 | 0 | 52.91% / -0.0003 | no drop | 1.8176 | 6 | 5.8142 | +3.9966 | 7 | fail: training loss still moving; validation loss descends 7 < 10 epochs |
| 1e-4 | cosine decay to zero | 0.5 | 0.3 | 2.22% / -0.0169 | no drop | 1.8057 | 17 | 2.7743 | +0.9686 | 17 | fail: training loss still moving |

## per-step MLP: all runs, validation top-1 and relative set size

| Peak learning rate | Schedule | Weight decay | Input dropout | Top-1 peak | at epoch | Top-1 at min loss | Top-1 last | Rel. size α = 0.05, min loss / last | Rel. size α = 0.1, min loss / last | Rel. size α = 0.2, min loss / last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-3 | constant rate | 0.1 | 0 | 0.421 | 7 | 0.418 | 0.328 | 0.546 / 0.758 | 0.405 / 0.623 | 0.264 / 0.436 |
| 1e-3 | constant rate | 0.1 | 0.3 | 0.421 | 6 | 0.421 | 0.366 | 0.539 / 0.606 | 0.407 / 0.467 | 0.256 / 0.307 |
| 1e-3 | constant rate | 0.5 | 0 | 0.422 | 7 | 0.419 | 0.329 | 0.547 / 0.766 | 0.404 / 0.615 | 0.263 / 0.403 |
| 1e-3 | constant rate | 0.5 | 0.3 | 0.422 | 12 | 0.416 | 0.376 | 0.543 / 0.584 | 0.405 / 0.441 | 0.251 / 0.285 |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | 0.421 | 7 | 0.418 | 0.333 | 0.546 / 0.747 | 0.405 / 0.619 | 0.264 / 0.438 |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 0.421 | 6 | 0.421 | 0.364 | 0.539 / 0.621 | 0.407 / 0.472 | 0.256 / 0.316 |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | 0.422 | 7 | 0.419 | 0.326 | 0.547 / 0.781 | 0.404 / 0.638 | 0.263 / 0.437 |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 0.422 | 12 | 0.416 | 0.345 | 0.543 / 0.658 | 0.405 / 0.513 | 0.251 / 0.338 |
| 1e-3 | cosine decay to zero | 0.1 | 0 | 0.421 | 7 | 0.418 | 0.329 | 0.546 / 0.743 | 0.405 / 0.610 | 0.264 / 0.434 |
| 1e-3 | cosine decay to zero | 0.1 | 0.3 | 0.421 | 6 | 0.421 | 0.362 | 0.539 / 0.623 | 0.407 / 0.475 | 0.256 / 0.318 |
| 1e-3 | cosine decay to zero | 0.5 | 0 | 0.422 | 7 | 0.419 | 0.329 | 0.547 / 0.780 | 0.404 / 0.647 | 0.263 / 0.428 |
| 1e-3 | cosine decay to zero | 0.5 | 0.3 | 0.422 | 12 | 0.416 | 0.346 | 0.543 / 0.649 | 0.405 / 0.507 | 0.251 / 0.334 |
| 3e-4 | constant rate | 0.1 | 0 | 0.417 | 7 | 0.413 | 0.323 | 0.544 / 0.771 | 0.397 / 0.631 | 0.259 / 0.454 |
| 3e-4 | constant rate | 0.1 | 0.3 | 0.426 | 13 | 0.423 | 0.357 | 0.537 / 0.652 | 0.397 / 0.486 | 0.257 / 0.318 |
| 3e-4 | constant rate | 0.5 | 0 | 0.416 | 7 | 0.412 | 0.320 | 0.546 / 0.810 | 0.395 / 0.664 | 0.260 / 0.464 |
| 3e-4 | constant rate | 0.5 | 0.3 | 0.425 | 13 | 0.422 | 0.351 | 0.542 / 0.640 | 0.398 / 0.482 | 0.255 / 0.317 |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | 0.417 | 7 | 0.413 | 0.327 | 0.544 / 0.767 | 0.397 / 0.628 | 0.259 / 0.450 |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 0.426 | 13 | 0.423 | 0.363 | 0.537 / 0.658 | 0.397 / 0.484 | 0.257 / 0.313 |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | 0.416 | 7 | 0.412 | 0.324 | 0.546 / 0.771 | 0.395 / 0.626 | 0.260 / 0.429 |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 0.425 | 13 | 0.422 | 0.356 | 0.542 / 0.636 | 0.398 / 0.497 | 0.255 / 0.326 |
| 3e-4 | cosine decay to zero | 0.1 | 0 | 0.417 | 7 | 0.413 | 0.325 | 0.544 / 0.768 | 0.397 / 0.625 | 0.259 / 0.449 |
| 3e-4 | cosine decay to zero | 0.1 | 0.3 | 0.426 | 13 | 0.423 | 0.363 | 0.537 / 0.659 | 0.397 / 0.488 | 0.257 / 0.316 |
| 3e-4 | cosine decay to zero | 0.5 | 0 | 0.416 | 7 | 0.412 | 0.331 | 0.546 / 0.772 | 0.395 / 0.616 | 0.260 / 0.420 |
| 3e-4 | cosine decay to zero | 0.5 | 0.3 | 0.425 | 13 | 0.422 | 0.350 | 0.542 / 0.640 | 0.398 / 0.495 | 0.255 / 0.332 |
| 1e-4 | constant rate | 0.1 | 0 | 0.422 | 8 | 0.416 | 0.322 | 0.551 / 0.780 | 0.398 / 0.632 | 0.259 / 0.440 |
| 1e-4 | constant rate | 0.1 | 0.3 | 0.422 | 14 | 0.422 | 0.363 | 0.537 / 0.644 | 0.400 / 0.491 | 0.256 / 0.322 |
| 1e-4 | constant rate | 0.5 | 0 | 0.421 | 8 | 0.416 | 0.329 | 0.552 / 0.764 | 0.397 / 0.621 | 0.260 / 0.416 |
| 1e-4 | constant rate | 0.5 | 0.3 | 0.423 | 14 | 0.418 | 0.351 | 0.540 / 0.647 | 0.396 / 0.492 | 0.258 / 0.326 |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | 0.422 | 8 | 0.416 | 0.325 | 0.551 / 0.783 | 0.398 / 0.639 | 0.259 / 0.454 |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 0.422 | 14 | 0.422 | 0.374 | 0.537 / 0.647 | 0.400 / 0.482 | 0.256 / 0.317 |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | 0.421 | 8 | 0.416 | 0.324 | 0.552 / 0.738 | 0.397 / 0.587 | 0.260 / 0.403 |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 0.423 | 14 | 0.418 | 0.347 | 0.540 / 0.650 | 0.396 / 0.509 | 0.258 / 0.333 |
| 1e-4 | cosine decay to zero | 0.1 | 0 | 0.422 | 8 | 0.416 | 0.323 | 0.551 / 0.803 | 0.398 / 0.656 | 0.259 / 0.463 |
| 1e-4 | cosine decay to zero | 0.1 | 0.3 | 0.423 | 14 | 0.423 | 0.373 | 0.537 / 0.650 | 0.400 / 0.488 | 0.256 / 0.319 |
| 1e-4 | cosine decay to zero | 0.5 | 0 | 0.421 | 8 | 0.417 | 0.334 | 0.552 / 0.734 | 0.397 / 0.581 | 0.260 / 0.404 |
| 1e-4 | cosine decay to zero | 0.5 | 0.3 | 0.422 | 14 | 0.418 | 0.347 | 0.540 / 0.644 | 0.396 / 0.502 | 0.258 / 0.328 |

## per-step MLP: all runs, test relative set size and coverage

| Peak learning rate | Schedule | Weight decay | Input dropout | α = 0.05: rel. size, min loss / last | α = 0.05: coverage, min loss / last | α = 0.1: rel. size, min loss / last | α = 0.1: coverage, min loss / last | α = 0.2: rel. size, min loss / last | α = 0.2: coverage, min loss / last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-3 | constant rate | 0.1 | 0 | 0.553 / 0.775 | 0.951 / 0.961 | 0.407 / 0.638 | 0.903 / 0.919 | 0.253 / 0.433 | 0.804 / 0.812 |
| 1e-3 | constant rate | 0.1 | 0.3 | 0.537 / 0.609 | 0.949 / 0.949 | 0.404 / 0.458 | 0.903 / 0.900 | 0.252 / 0.306 | 0.797 / 0.802 |
| 1e-3 | constant rate | 0.5 | 0 | 0.558 / 0.771 | 0.952 / 0.954 | 0.407 / 0.615 | 0.904 / 0.899 | 0.252 / 0.432 | 0.802 / 0.819 |
| 1e-3 | constant rate | 0.5 | 0.3 | 0.546 / 0.594 | 0.951 / 0.952 | 0.395 / 0.441 | 0.899 / 0.903 | 0.254 / 0.279 | 0.800 / 0.803 |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | 0.553 / 0.758 | 0.951 / 0.957 | 0.407 / 0.614 | 0.903 / 0.904 | 0.253 / 0.426 | 0.804 / 0.796 |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 0.537 / 0.642 | 0.949 / 0.954 | 0.404 / 0.482 | 0.903 / 0.902 | 0.252 / 0.315 | 0.797 / 0.797 |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | 0.558 / 0.811 | 0.952 / 0.958 | 0.407 / 0.668 | 0.904 / 0.910 | 0.252 / 0.456 | 0.802 / 0.819 |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 0.546 / 0.664 | 0.951 / 0.952 | 0.395 / 0.512 | 0.899 / 0.904 | 0.254 / 0.343 | 0.800 / 0.808 |
| 1e-3 | cosine decay to zero | 0.1 | 0 | 0.553 / 0.746 | 0.951 / 0.949 | 0.407 / 0.615 | 0.903 / 0.902 | 0.253 / 0.435 | 0.804 / 0.805 |
| 1e-3 | cosine decay to zero | 0.1 | 0.3 | 0.537 / 0.636 | 0.949 / 0.953 | 0.404 / 0.484 | 0.903 / 0.902 | 0.252 / 0.318 | 0.797 / 0.799 |
| 1e-3 | cosine decay to zero | 0.5 | 0 | 0.558 / 0.811 | 0.952 / 0.961 | 0.407 / 0.664 | 0.904 / 0.913 | 0.252 / 0.439 | 0.802 / 0.813 |
| 1e-3 | cosine decay to zero | 0.5 | 0.3 | 0.546 / 0.651 | 0.951 / 0.949 | 0.395 / 0.500 | 0.899 / 0.898 | 0.254 / 0.329 | 0.800 / 0.801 |
| 3e-4 | constant rate | 0.1 | 0 | 0.537 / 0.792 | 0.948 / 0.961 | 0.396 / 0.662 | 0.899 / 0.921 | 0.252 / 0.467 | 0.799 / 0.823 |
| 3e-4 | constant rate | 0.1 | 0.3 | 0.545 / 0.632 | 0.953 / 0.950 | 0.399 / 0.488 | 0.904 / 0.905 | 0.250 / 0.314 | 0.798 / 0.800 |
| 3e-4 | constant rate | 0.5 | 0 | 0.538 / 0.809 | 0.948 / 0.954 | 0.397 / 0.668 | 0.901 / 0.905 | 0.252 / 0.446 | 0.799 / 0.799 |
| 3e-4 | constant rate | 0.5 | 0.3 | 0.541 / 0.622 | 0.952 / 0.952 | 0.403 / 0.489 | 0.905 / 0.906 | 0.251 / 0.315 | 0.797 / 0.805 |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | 0.537 / 0.789 | 0.948 / 0.964 | 0.396 / 0.649 | 0.899 / 0.917 | 0.252 / 0.463 | 0.799 / 0.821 |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 0.545 / 0.641 | 0.953 / 0.953 | 0.399 / 0.496 | 0.904 / 0.906 | 0.250 / 0.326 | 0.798 / 0.810 |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | 0.538 / 0.789 | 0.948 / 0.960 | 0.397 / 0.653 | 0.901 / 0.918 | 0.252 / 0.434 | 0.799 / 0.816 |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 0.541 / 0.648 | 0.952 / 0.952 | 0.403 / 0.492 | 0.905 / 0.899 | 0.251 / 0.337 | 0.797 / 0.807 |
| 3e-4 | cosine decay to zero | 0.1 | 0 | 0.537 / 0.792 | 0.948 / 0.965 | 0.396 / 0.664 | 0.899 / 0.924 | 0.252 / 0.466 | 0.799 / 0.818 |
| 3e-4 | cosine decay to zero | 0.1 | 0.3 | 0.544 / 0.648 | 0.953 / 0.956 | 0.399 / 0.506 | 0.904 / 0.908 | 0.250 / 0.325 | 0.798 / 0.808 |
| 3e-4 | cosine decay to zero | 0.5 | 0 | 0.538 / 0.777 | 0.948 / 0.958 | 0.397 / 0.647 | 0.901 / 0.919 | 0.252 / 0.427 | 0.799 / 0.814 |
| 3e-4 | cosine decay to zero | 0.5 | 0.3 | 0.541 / 0.652 | 0.952 / 0.951 | 0.403 / 0.496 | 0.905 / 0.899 | 0.251 / 0.332 | 0.797 / 0.802 |
| 1e-4 | constant rate | 0.1 | 0 | 0.540 / 0.785 | 0.948 / 0.960 | 0.402 / 0.636 | 0.904 / 0.910 | 0.252 / 0.439 | 0.800 / 0.816 |
| 1e-4 | constant rate | 0.1 | 0.3 | 0.537 / 0.632 | 0.948 / 0.949 | 0.394 / 0.488 | 0.900 / 0.906 | 0.250 / 0.320 | 0.801 / 0.799 |
| 1e-4 | constant rate | 0.5 | 0 | 0.541 / 0.761 | 0.948 / 0.955 | 0.401 / 0.614 | 0.904 / 0.906 | 0.252 / 0.426 | 0.798 / 0.810 |
| 1e-4 | constant rate | 0.5 | 0.3 | 0.534 / 0.634 | 0.949 / 0.949 | 0.389 / 0.486 | 0.899 / 0.902 | 0.251 / 0.322 | 0.801 / 0.799 |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | 0.540 / 0.788 | 0.948 / 0.960 | 0.402 / 0.663 | 0.904 / 0.918 | 0.252 / 0.451 | 0.800 / 0.808 |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 0.537 / 0.633 | 0.948 / 0.951 | 0.394 / 0.482 | 0.900 / 0.905 | 0.250 / 0.317 | 0.801 / 0.799 |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | 0.541 / 0.739 | 0.948 / 0.957 | 0.401 / 0.595 | 0.904 / 0.910 | 0.252 / 0.399 | 0.798 / 0.804 |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 0.534 / 0.643 | 0.949 / 0.951 | 0.389 / 0.495 | 0.899 / 0.900 | 0.251 / 0.337 | 0.801 / 0.799 |
| 1e-4 | cosine decay to zero | 0.1 | 0 | 0.540 / 0.806 | 0.948 / 0.961 | 0.402 / 0.664 | 0.903 / 0.912 | 0.252 / 0.458 | 0.800 / 0.808 |
| 1e-4 | cosine decay to zero | 0.1 | 0.3 | 0.537 / 0.634 | 0.948 / 0.951 | 0.394 / 0.486 | 0.900 / 0.905 | 0.250 / 0.321 | 0.802 / 0.803 |
| 1e-4 | cosine decay to zero | 0.5 | 0 | 0.541 / 0.744 | 0.948 / 0.956 | 0.401 / 0.591 | 0.904 / 0.906 | 0.252 / 0.403 | 0.798 / 0.807 |
| 1e-4 | cosine decay to zero | 0.5 | 0.3 | 0.534 / 0.651 | 0.949 / 0.951 | 0.389 / 0.499 | 0.900 / 0.900 | 0.251 / 0.334 | 0.801 / 0.796 |

## 1-layer Transformer: all runs, training and validation loss

| Peak learning rate | Schedule | Weight decay | Input dropout | Train-loss change, last 10% (rel. / abs.) | Same, before the first drop | Val. loss min | at epoch | Val. loss last | Gap last − min | Epochs of descent | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-3 | constant rate | 0.1 | 0 | 0.19% / -0.0002 | no drop | 1.8237 | 4 | 5.1056 | +3.2819 | 4 | fail: validation loss descends 4 < 10 epochs |
| 1e-3 | constant rate | 0.1 | 0.3 | 0.76% / -0.0057 | no drop | 1.7923 | 6 | 2.7661 | +0.9738 | 6 | fail: validation loss descends 6 < 10 epochs |
| 1e-3 | constant rate | 0.5 | 0 | 0.06% / -0.0002 | no drop | 1.8255 | 4 | 4.3179 | +2.4924 | 4 | fail: validation loss descends 4 < 10 epochs |
| 1e-3 | constant rate | 0.5 | 0.3 | 0.65% / -0.0065 | no drop | 1.7931 | 6 | 2.5027 | +0.7097 | 7 | fail: validation loss descends 7 < 10 epochs |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | 17.79% / -0.0005 | 1.47% / -0.0019 (epochs 1–250) | 1.8237 | 4 | 6.2865 | +4.4628 | 4 | fail: training loss still moving; validation loss descends 4 < 10 epochs |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 0.99% / -0.0054 | 1.09% / -0.0088 (epochs 1–250) | 1.7923 | 6 | 3.1247 | +1.3324 | 6 | fail: validation loss descends 6 < 10 epochs |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | 17.77% / -0.0001 | 2.45% / -0.0076 (epochs 1–250) | 1.8255 | 4 | 7.2403 | +5.4147 | 4 | fail: training loss still moving; validation loss descends 4 < 10 epochs |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 1.59% / -0.0103 | 0.22% / -0.0029 (epochs 1–250) | 1.7931 | 6 | 3.3923 | +1.5992 | 7 | fail: training loss still moving; validation loss descends 7 < 10 epochs |
| 1e-3 | cosine decay to zero | 0.1 | 0 | 53.84% / -0.0025 | no drop | 1.8237 | 4 | 6.3017 | +4.4780 | 4 | fail: training loss still moving; validation loss descends 4 < 10 epochs |
| 1e-3 | cosine decay to zero | 0.1 | 0.3 | 3.34% / -0.0181 | no drop | 1.7923 | 6 | 3.1713 | +1.3790 | 6 | fail: training loss still moving; validation loss descends 6 < 10 epochs |
| 1e-3 | cosine decay to zero | 0.5 | 0 | 95.19% / -0.0057 | no drop | 1.8255 | 4 | 6.8907 | +5.0652 | 4 | fail: training loss still moving; validation loss descends 4 < 10 epochs |
| 1e-3 | cosine decay to zero | 0.5 | 0.3 | 11.47% / -0.0659 | no drop | 1.7931 | 6 | 3.4042 | +1.6112 | 7 | fail: training loss still moving; validation loss descends 7 < 10 epochs |
| 3e-4 | constant rate | 0.1 | 0 | 2.82% / -0.0015 | no drop | 1.8368 | 6 | 5.4019 | +3.5651 | 5 | fail: training loss still moving; validation loss descends 5 < 10 epochs |
| 3e-4 | constant rate | 0.1 | 0.3 | 1.21% / -0.0081 | no drop | 1.7939 | 9 | 2.8562 | +1.0622 | 9 | fail: training loss still moving; validation loss descends 9 < 10 epochs |
| 3e-4 | constant rate | 0.5 | 0 | 2.45% / -0.0026 | no drop | 1.8359 | 6 | 5.4632 | +3.6273 | 5 | fail: training loss still moving; validation loss descends 5 < 10 epochs |
| 3e-4 | constant rate | 0.5 | 0.3 | 0.94% / -0.0081 | no drop | 1.7948 | 9 | 2.6152 | +0.8204 | 10 | **pass** |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | 15.04% / -0.0003 | 4.21% / -0.0029 (epochs 1–250) | 1.8368 | 6 | 6.1781 | +4.3412 | 5 | fail: training loss still moving; validation loss descends 5 < 10 epochs |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 0.41% / -0.0024 | 1.75% / -0.0131 (epochs 1–250) | 1.7939 | 9 | 2.9074 | +1.1135 | 9 | fail: validation loss descends 9 < 10 epochs |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | 29.69% / -0.0001 | 5.28% / -0.0081 (epochs 1–250) | 1.8359 | 6 | 7.2352 | +5.3994 | 5 | fail: training loss still moving; validation loss descends 5 < 10 epochs |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 0.87% / -0.0056 | 0.16% / -0.0016 (epochs 1–250) | 1.7948 | 9 | 2.9760 | +1.1812 | 10 | **pass** |
| 3e-4 | cosine decay to zero | 0.1 | 0 | 42.56% / -0.0011 | no drop | 1.8368 | 6 | 6.3099 | +4.4730 | 5 | fail: training loss still moving; validation loss descends 5 < 10 epochs |
| 3e-4 | cosine decay to zero | 0.1 | 0.3 | 1.44% / -0.0083 | no drop | 1.7939 | 9 | 2.9536 | +1.1597 | 9 | fail: training loss still moving; validation loss descends 9 < 10 epochs |
| 3e-4 | cosine decay to zero | 0.5 | 0 | 81.10% / -0.0012 | no drop | 1.8359 | 6 | 7.1440 | +5.3082 | 5 | fail: training loss still moving; validation loss descends 5 < 10 epochs |
| 3e-4 | cosine decay to zero | 0.5 | 0.3 | 4.66% / -0.0303 | no drop | 1.7948 | 9 | 2.9606 | +1.1658 | 10 | fail: training loss still moving |
| 1e-4 | constant rate | 0.1 | 0 | 5.58% / -0.0015 | no drop | 1.8350 | 6 | 5.9605 | +4.1255 | 6 | fail: training loss still moving; validation loss descends 6 < 10 epochs |
| 1e-4 | constant rate | 0.1 | 0.3 | 2.45% / -0.0167 | no drop | 1.8068 | 17 | 2.8059 | +0.9991 | 21 | fail: training loss still moving |
| 1e-4 | constant rate | 0.5 | 0 | 1.40% / +0.0007 | no drop | 1.8341 | 6 | 5.1592 | +3.3250 | 6 | fail: training loss still moving; validation loss descends 6 < 10 epochs |
| 1e-4 | constant rate | 0.5 | 0.3 | 0.69% / -0.0058 | no drop | 1.8068 | 17 | 2.5060 | +0.6993 | 21 | **pass** |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | 11.77% / -0.0001 | 12.49% / -0.0064 (epochs 1–250) | 1.8350 | 6 | 6.2929 | +4.4579 | 6 | fail: training loss still moving; validation loss descends 6 < 10 epochs |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 0.24% / -0.0016 | 2.95% / -0.0242 (epochs 1–250) | 1.8068 | 17 | 2.7297 | +0.9229 | 21 | **pass** |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | 40.70% / -0.0001 | 13.82% / -0.0100 (epochs 1–250) | 1.8341 | 6 | 5.5745 | +3.7403 | 6 | fail: training loss still moving; validation loss descends 6 < 10 epochs |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 0.38% / -0.0026 | 1.95% / -0.0178 (epochs 1–250) | 1.8068 | 17 | 2.6597 | +0.8529 | 21 | **pass** |
| 1e-4 | cosine decay to zero | 0.1 | 0 | 40.03% / -0.0005 | no drop | 1.8350 | 6 | 6.5089 | +4.6739 | 6 | fail: training loss still moving; validation loss descends 6 < 10 epochs |
| 1e-4 | cosine decay to zero | 0.1 | 0.3 | 0.99% / -0.0066 | no drop | 1.8068 | 17 | 2.7580 | +0.9512 | 21 | **pass** |
| 1e-4 | cosine decay to zero | 0.5 | 0 | 79.04% / -0.0004 | no drop | 1.8341 | 6 | 5.4881 | +3.6540 | 6 | fail: training loss still moving; validation loss descends 6 < 10 epochs |
| 1e-4 | cosine decay to zero | 0.5 | 0.3 | 1.86% / -0.0126 | no drop | 1.8068 | 17 | 2.6842 | +0.8774 | 21 | fail: training loss still moving |

## 1-layer Transformer: all runs, validation top-1 and relative set size

| Peak learning rate | Schedule | Weight decay | Input dropout | Top-1 peak | at epoch | Top-1 at min loss | Top-1 last | Rel. size α = 0.05, min loss / last | Rel. size α = 0.1, min loss / last | Rel. size α = 0.2, min loss / last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-3 | constant rate | 0.1 | 0 | 0.420 | 7 | 0.417 | 0.320 | 0.540 / 0.762 | 0.400 / 0.624 | 0.262 / 0.427 |
| 1e-3 | constant rate | 0.1 | 0.3 | 0.425 | 10 | 0.424 | 0.370 | 0.530 / 0.641 | 0.386 / 0.479 | 0.250 / 0.307 |
| 1e-3 | constant rate | 0.5 | 0 | 0.419 | 7 | 0.414 | 0.297 | 0.545 / 0.780 | 0.406 / 0.637 | 0.262 / 0.440 |
| 1e-3 | constant rate | 0.5 | 0.3 | 0.424 | 13 | 0.423 | 0.366 | 0.535 / 0.658 | 0.385 / 0.510 | 0.250 / 0.328 |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | 0.420 | 7 | 0.417 | 0.347 | 0.540 / 0.768 | 0.400 / 0.637 | 0.262 / 0.463 |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 0.425 | 10 | 0.424 | 0.382 | 0.530 / 0.639 | 0.386 / 0.477 | 0.250 / 0.306 |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | 0.419 | 7 | 0.414 | 0.282 | 0.545 / 0.840 | 0.406 / 0.742 | 0.262 / 0.575 |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 0.424 | 13 | 0.423 | 0.359 | 0.535 / 0.713 | 0.385 / 0.541 | 0.250 / 0.351 |
| 1e-3 | cosine decay to zero | 0.1 | 0 | 0.420 | 7 | 0.417 | 0.348 | 0.540 / 0.766 | 0.400 / 0.634 | 0.262 / 0.450 |
| 1e-3 | cosine decay to zero | 0.1 | 0.3 | 0.425 | 10 | 0.424 | 0.385 | 0.530 / 0.636 | 0.386 / 0.479 | 0.250 / 0.309 |
| 1e-3 | cosine decay to zero | 0.5 | 0 | 0.419 | 7 | 0.414 | 0.281 | 0.545 / 0.832 | 0.406 / 0.736 | 0.262 / 0.557 |
| 1e-3 | cosine decay to zero | 0.5 | 0.3 | 0.424 | 13 | 0.423 | 0.349 | 0.535 / 0.694 | 0.385 / 0.538 | 0.250 / 0.350 |
| 3e-4 | constant rate | 0.1 | 0 | 0.421 | 5 | 0.415 | 0.341 | 0.558 / 0.750 | 0.407 / 0.608 | 0.257 / 0.409 |
| 3e-4 | constant rate | 0.1 | 0.3 | 0.427 | 10 | 0.423 | 0.368 | 0.529 / 0.620 | 0.395 / 0.470 | 0.248 / 0.311 |
| 3e-4 | constant rate | 0.5 | 0 | 0.422 | 7 | 0.417 | 0.301 | 0.560 / 0.795 | 0.404 / 0.688 | 0.256 / 0.480 |
| 3e-4 | constant rate | 0.5 | 0.3 | 0.425 | 16 | 0.424 | 0.373 | 0.533 / 0.655 | 0.396 / 0.494 | 0.250 / 0.320 |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | 0.421 | 5 | 0.415 | 0.344 | 0.558 / 0.771 | 0.407 / 0.632 | 0.257 / 0.421 |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 0.427 | 10 | 0.423 | 0.374 | 0.529 / 0.621 | 0.395 / 0.459 | 0.248 / 0.301 |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | 0.422 | 7 | 0.417 | 0.298 | 0.560 / 0.857 | 0.404 / 0.761 | 0.256 / 0.586 |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 0.425 | 16 | 0.424 | 0.362 | 0.533 / 0.641 | 0.396 / 0.491 | 0.250 / 0.317 |
| 3e-4 | cosine decay to zero | 0.1 | 0 | 0.421 | 5 | 0.415 | 0.344 | 0.558 / 0.763 | 0.407 / 0.635 | 0.257 / 0.431 |
| 3e-4 | cosine decay to zero | 0.1 | 0.3 | 0.427 | 10 | 0.423 | 0.370 | 0.529 / 0.614 | 0.395 / 0.455 | 0.248 / 0.304 |
| 3e-4 | cosine decay to zero | 0.5 | 0 | 0.422 | 7 | 0.417 | 0.309 | 0.560 / 0.853 | 0.404 / 0.746 | 0.256 / 0.572 |
| 3e-4 | cosine decay to zero | 0.5 | 0.3 | 0.425 | 16 | 0.424 | 0.362 | 0.533 / 0.647 | 0.396 / 0.484 | 0.250 / 0.315 |
| 1e-4 | constant rate | 0.1 | 0 | 0.423 | 9 | 0.421 | 0.342 | 0.556 / 0.755 | 0.403 / 0.613 | 0.263 / 0.426 |
| 1e-4 | constant rate | 0.1 | 0.3 | 0.427 | 22 | 0.419 | 0.377 | 0.534 / 0.630 | 0.400 / 0.463 | 0.253 / 0.299 |
| 1e-4 | constant rate | 0.5 | 0 | 0.422 | 9 | 0.421 | 0.329 | 0.557 / 0.819 | 0.403 / 0.701 | 0.263 / 0.516 |
| 1e-4 | constant rate | 0.5 | 0.3 | 0.427 | 22 | 0.420 | 0.365 | 0.534 / 0.638 | 0.399 / 0.478 | 0.252 / 0.301 |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | 0.423 | 9 | 0.421 | 0.335 | 0.556 / 0.756 | 0.403 / 0.629 | 0.263 / 0.437 |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 0.427 | 22 | 0.419 | 0.380 | 0.534 / 0.608 | 0.400 / 0.454 | 0.253 / 0.298 |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | 0.422 | 9 | 0.421 | 0.338 | 0.557 / 0.811 | 0.403 / 0.693 | 0.263 / 0.516 |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 0.427 | 22 | 0.420 | 0.373 | 0.534 / 0.634 | 0.399 / 0.473 | 0.252 / 0.311 |
| 1e-4 | cosine decay to zero | 0.1 | 0 | 0.423 | 9 | 0.421 | 0.333 | 0.556 / 0.767 | 0.403 / 0.635 | 0.263 / 0.442 |
| 1e-4 | cosine decay to zero | 0.1 | 0.3 | 0.427 | 22 | 0.419 | 0.383 | 0.534 / 0.614 | 0.400 / 0.456 | 0.253 / 0.299 |
| 1e-4 | cosine decay to zero | 0.5 | 0 | 0.422 | 9 | 0.421 | 0.332 | 0.557 / 0.798 | 0.403 / 0.688 | 0.263 / 0.517 |
| 1e-4 | cosine decay to zero | 0.5 | 0.3 | 0.427 | 22 | 0.420 | 0.370 | 0.534 / 0.635 | 0.399 / 0.476 | 0.252 / 0.310 |

## 1-layer Transformer: all runs, test relative set size and coverage

| Peak learning rate | Schedule | Weight decay | Input dropout | α = 0.05: rel. size, min loss / last | α = 0.05: coverage, min loss / last | α = 0.1: rel. size, min loss / last | α = 0.1: coverage, min loss / last | α = 0.2: rel. size, min loss / last | α = 0.2: coverage, min loss / last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-3 | constant rate | 0.1 | 0 | 0.534 / 0.728 | 0.949 / 0.945 | 0.397 / 0.602 | 0.901 / 0.902 | 0.248 / 0.414 | 0.802 / 0.806 |
| 1e-3 | constant rate | 0.1 | 0.3 | 0.520 / 0.615 | 0.947 / 0.949 | 0.384 / 0.467 | 0.899 / 0.898 | 0.243 / 0.304 | 0.799 / 0.790 |
| 1e-3 | constant rate | 0.5 | 0 | 0.536 / 0.774 | 0.950 / 0.948 | 0.400 / 0.637 | 0.901 / 0.898 | 0.250 / 0.436 | 0.804 / 0.801 |
| 1e-3 | constant rate | 0.5 | 0.3 | 0.522 / 0.668 | 0.950 / 0.955 | 0.385 / 0.508 | 0.897 / 0.906 | 0.245 / 0.323 | 0.800 / 0.793 |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | 0.534 / 0.776 | 0.949 / 0.951 | 0.397 / 0.643 | 0.901 / 0.907 | 0.248 / 0.442 | 0.802 / 0.799 |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 0.520 / 0.643 | 0.947 / 0.951 | 0.384 / 0.481 | 0.899 / 0.900 | 0.243 / 0.310 | 0.799 / 0.794 |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | 0.536 / 0.841 | 0.950 / 0.946 | 0.400 / 0.750 | 0.901 / 0.906 | 0.250 / 0.573 | 0.804 / 0.803 |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 0.522 / 0.704 | 0.950 / 0.953 | 0.385 / 0.550 | 0.897 / 0.909 | 0.245 / 0.352 | 0.800 / 0.805 |
| 1e-3 | cosine decay to zero | 0.1 | 0 | 0.534 / 0.770 | 0.949 / 0.954 | 0.397 / 0.642 | 0.901 / 0.909 | 0.248 / 0.451 | 0.802 / 0.805 |
| 1e-3 | cosine decay to zero | 0.1 | 0.3 | 0.520 / 0.635 | 0.947 / 0.950 | 0.384 / 0.488 | 0.899 / 0.901 | 0.243 / 0.312 | 0.799 / 0.797 |
| 1e-3 | cosine decay to zero | 0.5 | 0 | 0.536 / 0.834 | 0.950 / 0.951 | 0.400 / 0.728 | 0.901 / 0.903 | 0.250 / 0.560 | 0.804 / 0.810 |
| 1e-3 | cosine decay to zero | 0.5 | 0.3 | 0.522 / 0.697 | 0.950 / 0.952 | 0.385 / 0.529 | 0.897 / 0.899 | 0.245 / 0.347 | 0.800 / 0.802 |
| 3e-4 | constant rate | 0.1 | 0 | 0.531 / 0.747 | 0.948 / 0.951 | 0.398 / 0.601 | 0.898 / 0.902 | 0.255 / 0.395 | 0.806 / 0.790 |
| 3e-4 | constant rate | 0.1 | 0.3 | 0.513 / 0.606 | 0.946 / 0.944 | 0.380 / 0.483 | 0.898 / 0.900 | 0.247 / 0.316 | 0.804 / 0.804 |
| 3e-4 | constant rate | 0.5 | 0 | 0.537 / 0.802 | 0.949 / 0.951 | 0.399 / 0.675 | 0.899 / 0.905 | 0.255 / 0.486 | 0.805 / 0.812 |
| 3e-4 | constant rate | 0.5 | 0.3 | 0.515 / 0.662 | 0.946 / 0.953 | 0.379 / 0.509 | 0.897 / 0.905 | 0.247 / 0.333 | 0.803 / 0.811 |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | 0.531 / 0.774 | 0.948 / 0.956 | 0.398 / 0.633 | 0.898 / 0.903 | 0.255 / 0.439 | 0.806 / 0.806 |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 0.513 / 0.618 | 0.946 / 0.948 | 0.380 / 0.483 | 0.898 / 0.902 | 0.247 / 0.308 | 0.804 / 0.800 |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | 0.537 / 0.856 | 0.949 / 0.951 | 0.399 / 0.763 | 0.899 / 0.903 | 0.255 / 0.605 | 0.805 / 0.809 |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 0.515 / 0.645 | 0.946 / 0.948 | 0.379 / 0.503 | 0.897 / 0.904 | 0.247 / 0.311 | 0.803 / 0.793 |
| 3e-4 | cosine decay to zero | 0.1 | 0 | 0.531 / 0.771 | 0.948 / 0.955 | 0.398 / 0.623 | 0.898 / 0.903 | 0.255 / 0.438 | 0.806 / 0.807 |
| 3e-4 | cosine decay to zero | 0.1 | 0.3 | 0.513 / 0.616 | 0.946 / 0.949 | 0.380 / 0.472 | 0.898 / 0.900 | 0.247 / 0.308 | 0.804 / 0.802 |
| 3e-4 | cosine decay to zero | 0.5 | 0 | 0.537 / 0.862 | 0.949 / 0.957 | 0.399 / 0.760 | 0.899 / 0.909 | 0.255 / 0.579 | 0.805 / 0.805 |
| 3e-4 | cosine decay to zero | 0.5 | 0.3 | 0.515 / 0.639 | 0.946 / 0.946 | 0.379 / 0.490 | 0.897 / 0.903 | 0.247 / 0.313 | 0.803 / 0.789 |
| 1e-4 | constant rate | 0.1 | 0 | 0.544 / 0.748 | 0.949 / 0.948 | 0.398 / 0.600 | 0.898 / 0.897 | 0.255 / 0.412 | 0.806 / 0.801 |
| 1e-4 | constant rate | 0.1 | 0.3 | 0.523 / 0.612 | 0.950 / 0.951 | 0.381 / 0.458 | 0.898 / 0.895 | 0.245 / 0.309 | 0.803 / 0.810 |
| 1e-4 | constant rate | 0.5 | 0 | 0.544 / 0.836 | 0.948 / 0.956 | 0.399 / 0.705 | 0.898 / 0.906 | 0.256 / 0.519 | 0.806 / 0.806 |
| 1e-4 | constant rate | 0.5 | 0.3 | 0.526 / 0.609 | 0.949 / 0.946 | 0.385 / 0.455 | 0.898 / 0.892 | 0.246 / 0.301 | 0.803 / 0.793 |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | 0.544 / 0.762 | 0.949 / 0.951 | 0.398 / 0.621 | 0.898 / 0.897 | 0.255 / 0.427 | 0.806 / 0.794 |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | 0.523 / 0.597 | 0.950 / 0.948 | 0.381 / 0.451 | 0.898 / 0.896 | 0.245 / 0.295 | 0.803 / 0.805 |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | 0.544 / 0.808 | 0.948 / 0.954 | 0.399 / 0.687 | 0.898 / 0.900 | 0.256 / 0.514 | 0.806 / 0.801 |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | 0.526 / 0.620 | 0.949 / 0.949 | 0.385 / 0.458 | 0.898 / 0.893 | 0.246 / 0.308 | 0.803 / 0.795 |
| 1e-4 | cosine decay to zero | 0.1 | 0 | 0.544 / 0.765 | 0.949 / 0.951 | 0.398 / 0.638 | 0.898 / 0.903 | 0.255 / 0.430 | 0.806 / 0.795 |
| 1e-4 | cosine decay to zero | 0.1 | 0.3 | 0.523 / 0.591 | 0.950 / 0.945 | 0.381 / 0.451 | 0.898 / 0.897 | 0.245 / 0.296 | 0.803 / 0.803 |
| 1e-4 | cosine decay to zero | 0.5 | 0 | 0.544 / 0.800 | 0.948 / 0.948 | 0.399 / 0.686 | 0.898 / 0.900 | 0.256 / 0.522 | 0.806 / 0.803 |
| 1e-4 | cosine decay to zero | 0.5 | 0.3 | 0.526 / 0.623 | 0.949 / 0.949 | 0.385 / 0.462 | 0.898 / 0.893 | 0.246 / 0.304 | 0.804 / 0.791 |

## per-step MLP: all runs, test top-k hit rates and coverage with its 95% interval over test problems

| Peak learning rate | Schedule | Weight decay | Input dropout | Checkpoint | Top-1 | Top-3 | Top-5 | Top-8 | α = 0.05: coverage (95% interval, problems) | α = 0.1: coverage (95% interval, problems) | α = 0.2: coverage (95% interval, problems) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-3 | constant rate | 0.1 | 0 | lowest val. loss | 0.440 | 0.712 | 0.840 | 0.926 | 0.951 (0.945–0.957) | 0.903 (0.894–0.911) | 0.804 (0.792–0.816) |
| 1e-3 | constant rate | 0.1 | 0 | last | 0.341 | 0.607 | 0.723 | 0.843 | 0.961 (0.956–0.967) | 0.919 (0.911–0.926) | 0.812 (0.802–0.823) |
| 1e-3 | constant rate | 0.1 | 0.3 | lowest val. loss | 0.431 | 0.716 | 0.840 | 0.925 | 0.949 (0.943–0.955) | 0.903 (0.895–0.912) | 0.797 (0.785–0.809) |
| 1e-3 | constant rate | 0.1 | 0.3 | last | 0.372 | 0.667 | 0.794 | 0.906 | 0.949 (0.942–0.955) | 0.900 (0.892–0.909) | 0.802 (0.790–0.815) |
| 1e-3 | constant rate | 0.5 | 0 | lowest val. loss | 0.438 | 0.712 | 0.839 | 0.926 | 0.952 (0.946–0.958) | 0.904 (0.895–0.912) | 0.802 (0.790–0.814) |
| 1e-3 | constant rate | 0.5 | 0 | last | 0.341 | 0.619 | 0.754 | 0.870 | 0.954 (0.947–0.959) | 0.899 (0.890–0.907) | 0.819 (0.807–0.830) |
| 1e-3 | constant rate | 0.5 | 0.3 | lowest val. loss | 0.431 | 0.710 | 0.837 | 0.923 | 0.951 (0.945–0.956) | 0.899 (0.891–0.907) | 0.800 (0.788–0.811) |
| 1e-3 | constant rate | 0.5 | 0.3 | last | 0.405 | 0.697 | 0.827 | 0.920 | 0.952 (0.946–0.958) | 0.903 (0.895–0.913) | 0.803 (0.792–0.815) |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | lowest val. loss | 0.440 | 0.712 | 0.840 | 0.926 | 0.951 (0.945–0.957) | 0.903 (0.894–0.911) | 0.804 (0.792–0.816) |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | last | 0.350 | 0.608 | 0.728 | 0.850 | 0.957 (0.951–0.962) | 0.904 (0.897–0.912) | 0.796 (0.784–0.807) |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | lowest val. loss | 0.431 | 0.716 | 0.840 | 0.925 | 0.949 (0.943–0.955) | 0.903 (0.895–0.912) | 0.797 (0.785–0.809) |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | last | 0.373 | 0.664 | 0.794 | 0.904 | 0.954 (0.948–0.960) | 0.902 (0.894–0.911) | 0.797 (0.785–0.809) |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | lowest val. loss | 0.438 | 0.712 | 0.839 | 0.926 | 0.952 (0.946–0.958) | 0.904 (0.895–0.912) | 0.802 (0.790–0.814) |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | last | 0.342 | 0.613 | 0.741 | 0.867 | 0.958 (0.953–0.964) | 0.910 (0.903–0.918) | 0.819 (0.809–0.830) |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | lowest val. loss | 0.431 | 0.710 | 0.837 | 0.923 | 0.951 (0.945–0.956) | 0.899 (0.891–0.907) | 0.800 (0.788–0.811) |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | last | 0.356 | 0.650 | 0.788 | 0.897 | 0.952 (0.946–0.958) | 0.904 (0.895–0.912) | 0.808 (0.797–0.820) |
| 1e-3 | cosine decay to zero | 0.1 | 0 | lowest val. loss | 0.440 | 0.712 | 0.840 | 0.926 | 0.951 (0.945–0.957) | 0.903 (0.894–0.911) | 0.804 (0.792–0.816) |
| 1e-3 | cosine decay to zero | 0.1 | 0 | last | 0.348 | 0.610 | 0.724 | 0.848 | 0.949 (0.943–0.955) | 0.902 (0.894–0.911) | 0.805 (0.794–0.816) |
| 1e-3 | cosine decay to zero | 0.1 | 0.3 | lowest val. loss | 0.431 | 0.716 | 0.840 | 0.925 | 0.949 (0.943–0.955) | 0.903 (0.895–0.912) | 0.797 (0.785–0.809) |
| 1e-3 | cosine decay to zero | 0.1 | 0.3 | last | 0.371 | 0.659 | 0.789 | 0.900 | 0.953 (0.947–0.959) | 0.902 (0.893–0.910) | 0.799 (0.786–0.811) |
| 1e-3 | cosine decay to zero | 0.5 | 0 | lowest val. loss | 0.438 | 0.712 | 0.839 | 0.926 | 0.952 (0.946–0.958) | 0.904 (0.895–0.912) | 0.802 (0.790–0.814) |
| 1e-3 | cosine decay to zero | 0.5 | 0 | last | 0.345 | 0.619 | 0.749 | 0.870 | 0.961 (0.955–0.966) | 0.913 (0.904–0.921) | 0.813 (0.802–0.825) |
| 1e-3 | cosine decay to zero | 0.5 | 0.3 | lowest val. loss | 0.431 | 0.710 | 0.837 | 0.923 | 0.951 (0.945–0.956) | 0.899 (0.891–0.907) | 0.800 (0.788–0.811) |
| 1e-3 | cosine decay to zero | 0.5 | 0.3 | last | 0.360 | 0.647 | 0.782 | 0.887 | 0.949 (0.943–0.955) | 0.898 (0.890–0.906) | 0.801 (0.789–0.814) |
| 3e-4 | constant rate | 0.1 | 0 | lowest val. loss | 0.434 | 0.710 | 0.839 | 0.924 | 0.948 (0.942–0.954) | 0.899 (0.891–0.909) | 0.799 (0.787–0.811) |
| 3e-4 | constant rate | 0.1 | 0 | last | 0.339 | 0.604 | 0.732 | 0.849 | 0.961 (0.956–0.966) | 0.921 (0.914–0.928) | 0.823 (0.812–0.833) |
| 3e-4 | constant rate | 0.1 | 0.3 | lowest val. loss | 0.435 | 0.714 | 0.840 | 0.926 | 0.953 (0.947–0.958) | 0.904 (0.896–0.912) | 0.798 (0.786–0.810) |
| 3e-4 | constant rate | 0.1 | 0.3 | last | 0.370 | 0.657 | 0.790 | 0.898 | 0.950 (0.944–0.956) | 0.905 (0.897–0.913) | 0.800 (0.788–0.813) |
| 3e-4 | constant rate | 0.5 | 0 | lowest val. loss | 0.434 | 0.712 | 0.838 | 0.923 | 0.948 (0.942–0.954) | 0.901 (0.892–0.910) | 0.799 (0.787–0.812) |
| 3e-4 | constant rate | 0.5 | 0 | last | 0.329 | 0.610 | 0.745 | 0.866 | 0.954 (0.948–0.960) | 0.905 (0.896–0.913) | 0.799 (0.787–0.811) |
| 3e-4 | constant rate | 0.5 | 0.3 | lowest val. loss | 0.433 | 0.717 | 0.844 | 0.927 | 0.952 (0.946–0.957) | 0.905 (0.897–0.913) | 0.797 (0.785–0.809) |
| 3e-4 | constant rate | 0.5 | 0.3 | last | 0.375 | 0.656 | 0.794 | 0.900 | 0.952 (0.946–0.958) | 0.906 (0.897–0.915) | 0.805 (0.792–0.817) |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | lowest val. loss | 0.434 | 0.710 | 0.839 | 0.924 | 0.948 (0.942–0.954) | 0.899 (0.891–0.909) | 0.799 (0.787–0.811) |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | last | 0.345 | 0.601 | 0.719 | 0.841 | 0.964 (0.960–0.969) | 0.917 (0.910–0.925) | 0.821 (0.810–0.832) |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | lowest val. loss | 0.435 | 0.714 | 0.840 | 0.926 | 0.953 (0.947–0.958) | 0.904 (0.896–0.912) | 0.798 (0.786–0.810) |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | last | 0.374 | 0.658 | 0.797 | 0.900 | 0.953 (0.947–0.958) | 0.906 (0.898–0.914) | 0.810 (0.797–0.821) |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | lowest val. loss | 0.434 | 0.712 | 0.838 | 0.923 | 0.948 (0.942–0.954) | 0.901 (0.892–0.910) | 0.799 (0.787–0.812) |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | last | 0.338 | 0.621 | 0.750 | 0.874 | 0.960 (0.955–0.966) | 0.918 (0.910–0.926) | 0.816 (0.805–0.827) |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | lowest val. loss | 0.433 | 0.717 | 0.844 | 0.927 | 0.952 (0.946–0.957) | 0.905 (0.897–0.913) | 0.797 (0.785–0.809) |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | last | 0.365 | 0.644 | 0.784 | 0.887 | 0.952 (0.946–0.958) | 0.899 (0.890–0.908) | 0.807 (0.796–0.819) |
| 3e-4 | cosine decay to zero | 0.1 | 0 | lowest val. loss | 0.434 | 0.710 | 0.839 | 0.924 | 0.948 (0.942–0.954) | 0.899 (0.891–0.909) | 0.799 (0.787–0.811) |
| 3e-4 | cosine decay to zero | 0.1 | 0 | last | 0.340 | 0.601 | 0.724 | 0.848 | 0.965 (0.960–0.970) | 0.924 (0.916–0.932) | 0.818 (0.808–0.828) |
| 3e-4 | cosine decay to zero | 0.1 | 0.3 | lowest val. loss | 0.435 | 0.714 | 0.840 | 0.926 | 0.953 (0.947–0.958) | 0.904 (0.896–0.912) | 0.798 (0.786–0.810) |
| 3e-4 | cosine decay to zero | 0.1 | 0.3 | last | 0.368 | 0.658 | 0.791 | 0.898 | 0.956 (0.951–0.961) | 0.908 (0.900–0.916) | 0.808 (0.797–0.820) |
| 3e-4 | cosine decay to zero | 0.5 | 0 | lowest val. loss | 0.434 | 0.712 | 0.838 | 0.923 | 0.948 (0.942–0.954) | 0.901 (0.892–0.910) | 0.799 (0.787–0.812) |
| 3e-4 | cosine decay to zero | 0.5 | 0 | last | 0.339 | 0.625 | 0.752 | 0.876 | 0.958 (0.952–0.963) | 0.919 (0.911–0.927) | 0.814 (0.802–0.825) |
| 3e-4 | cosine decay to zero | 0.5 | 0.3 | lowest val. loss | 0.433 | 0.717 | 0.844 | 0.927 | 0.952 (0.946–0.957) | 0.905 (0.897–0.913) | 0.797 (0.785–0.809) |
| 3e-4 | cosine decay to zero | 0.5 | 0.3 | last | 0.367 | 0.645 | 0.778 | 0.886 | 0.951 (0.945–0.956) | 0.899 (0.891–0.908) | 0.802 (0.790–0.813) |
| 1e-4 | constant rate | 0.1 | 0 | lowest val. loss | 0.435 | 0.715 | 0.837 | 0.928 | 0.948 (0.942–0.954) | 0.904 (0.895–0.913) | 0.800 (0.788–0.813) |
| 1e-4 | constant rate | 0.1 | 0 | last | 0.332 | 0.603 | 0.743 | 0.857 | 0.960 (0.955–0.966) | 0.910 (0.901–0.918) | 0.816 (0.803–0.826) |
| 1e-4 | constant rate | 0.1 | 0.3 | lowest val. loss | 0.439 | 0.715 | 0.842 | 0.926 | 0.948 (0.942–0.954) | 0.900 (0.892–0.909) | 0.801 (0.790–0.813) |
| 1e-4 | constant rate | 0.1 | 0.3 | last | 0.368 | 0.664 | 0.793 | 0.900 | 0.949 (0.943–0.954) | 0.906 (0.897–0.914) | 0.799 (0.788–0.811) |
| 1e-4 | constant rate | 0.5 | 0 | lowest val. loss | 0.434 | 0.714 | 0.837 | 0.928 | 0.948 (0.942–0.954) | 0.904 (0.895–0.913) | 0.798 (0.787–0.811) |
| 1e-4 | constant rate | 0.5 | 0 | last | 0.339 | 0.603 | 0.746 | 0.868 | 0.955 (0.949–0.961) | 0.906 (0.896–0.914) | 0.810 (0.798–0.823) |
| 1e-4 | constant rate | 0.5 | 0.3 | lowest val. loss | 0.440 | 0.714 | 0.847 | 0.928 | 0.949 (0.943–0.955) | 0.899 (0.891–0.908) | 0.801 (0.790–0.813) |
| 1e-4 | constant rate | 0.5 | 0.3 | last | 0.365 | 0.647 | 0.786 | 0.899 | 0.949 (0.943–0.955) | 0.902 (0.893–0.911) | 0.799 (0.788–0.811) |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | lowest val. loss | 0.435 | 0.715 | 0.837 | 0.928 | 0.948 (0.942–0.954) | 0.904 (0.895–0.913) | 0.800 (0.788–0.813) |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | last | 0.328 | 0.600 | 0.728 | 0.847 | 0.960 (0.954–0.965) | 0.918 (0.910–0.926) | 0.808 (0.796–0.820) |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | lowest val. loss | 0.439 | 0.715 | 0.842 | 0.926 | 0.948 (0.942–0.954) | 0.900 (0.892–0.909) | 0.801 (0.790–0.813) |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | last | 0.375 | 0.665 | 0.800 | 0.905 | 0.951 (0.945–0.957) | 0.905 (0.897–0.914) | 0.799 (0.787–0.812) |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | lowest val. loss | 0.434 | 0.714 | 0.837 | 0.928 | 0.948 (0.942–0.954) | 0.904 (0.895–0.913) | 0.798 (0.787–0.811) |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | last | 0.344 | 0.610 | 0.746 | 0.870 | 0.957 (0.951–0.963) | 0.910 (0.902–0.919) | 0.804 (0.792–0.816) |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | lowest val. loss | 0.440 | 0.714 | 0.847 | 0.928 | 0.949 (0.943–0.955) | 0.899 (0.891–0.908) | 0.801 (0.790–0.813) |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | last | 0.369 | 0.647 | 0.783 | 0.893 | 0.951 (0.945–0.957) | 0.900 (0.891–0.909) | 0.799 (0.787–0.811) |
| 1e-4 | cosine decay to zero | 0.1 | 0 | lowest val. loss | 0.435 | 0.715 | 0.837 | 0.928 | 0.948 (0.942–0.954) | 0.903 (0.895–0.912) | 0.800 (0.788–0.813) |
| 1e-4 | cosine decay to zero | 0.1 | 0 | last | 0.325 | 0.597 | 0.724 | 0.848 | 0.961 (0.956–0.967) | 0.912 (0.903–0.920) | 0.808 (0.796–0.819) |
| 1e-4 | cosine decay to zero | 0.1 | 0.3 | lowest val. loss | 0.439 | 0.715 | 0.842 | 0.926 | 0.948 (0.942–0.954) | 0.900 (0.892–0.909) | 0.802 (0.790–0.813) |
| 1e-4 | cosine decay to zero | 0.1 | 0.3 | last | 0.372 | 0.664 | 0.801 | 0.904 | 0.951 (0.945–0.957) | 0.905 (0.897–0.914) | 0.803 (0.792–0.815) |
| 1e-4 | cosine decay to zero | 0.5 | 0 | lowest val. loss | 0.434 | 0.714 | 0.837 | 0.928 | 0.948 (0.942–0.954) | 0.904 (0.895–0.913) | 0.798 (0.787–0.811) |
| 1e-4 | cosine decay to zero | 0.5 | 0 | last | 0.342 | 0.615 | 0.747 | 0.871 | 0.956 (0.950–0.962) | 0.906 (0.898–0.914) | 0.807 (0.795–0.820) |
| 1e-4 | cosine decay to zero | 0.5 | 0.3 | lowest val. loss | 0.440 | 0.714 | 0.847 | 0.928 | 0.949 (0.943–0.955) | 0.900 (0.891–0.909) | 0.801 (0.790–0.813) |
| 1e-4 | cosine decay to zero | 0.5 | 0.3 | last | 0.363 | 0.644 | 0.782 | 0.891 | 0.951 (0.945–0.957) | 0.900 (0.891–0.908) | 0.796 (0.784–0.807) |

## 1-layer Transformer: all runs, test top-k hit rates and coverage with its 95% interval over test problems

| Peak learning rate | Schedule | Weight decay | Input dropout | Checkpoint | Top-1 | Top-3 | Top-5 | Top-8 | α = 0.05: coverage (95% interval, problems) | α = 0.1: coverage (95% interval, problems) | α = 0.2: coverage (95% interval, problems) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-3 | constant rate | 0.1 | 0 | lowest val. loss | 0.439 | 0.718 | 0.839 | 0.929 | 0.949 (0.943–0.955) | 0.901 (0.892–0.909) | 0.802 (0.789–0.814) |
| 1e-3 | constant rate | 0.1 | 0 | last | 0.342 | 0.619 | 0.757 | 0.878 | 0.945 (0.939–0.952) | 0.902 (0.894–0.910) | 0.806 (0.795–0.818) |
| 1e-3 | constant rate | 0.1 | 0.3 | lowest val. loss | 0.438 | 0.719 | 0.846 | 0.930 | 0.947 (0.941–0.953) | 0.899 (0.891–0.908) | 0.799 (0.787–0.811) |
| 1e-3 | constant rate | 0.1 | 0.3 | last | 0.394 | 0.662 | 0.791 | 0.897 | 0.949 (0.942–0.955) | 0.898 (0.889–0.906) | 0.790 (0.779–0.802) |
| 1e-3 | constant rate | 0.5 | 0 | lowest val. loss | 0.438 | 0.714 | 0.840 | 0.927 | 0.950 (0.944–0.956) | 0.901 (0.892–0.910) | 0.804 (0.792–0.816) |
| 1e-3 | constant rate | 0.5 | 0 | last | 0.317 | 0.575 | 0.713 | 0.842 | 0.948 (0.942–0.954) | 0.898 (0.890–0.905) | 0.801 (0.789–0.812) |
| 1e-3 | constant rate | 0.5 | 0.3 | lowest val. loss | 0.435 | 0.718 | 0.847 | 0.928 | 0.950 (0.943–0.955) | 0.897 (0.889–0.906) | 0.800 (0.789–0.812) |
| 1e-3 | constant rate | 0.5 | 0.3 | last | 0.381 | 0.648 | 0.776 | 0.887 | 0.955 (0.949–0.962) | 0.906 (0.897–0.915) | 0.793 (0.781–0.805) |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | lowest val. loss | 0.439 | 0.718 | 0.839 | 0.929 | 0.949 (0.943–0.955) | 0.901 (0.892–0.909) | 0.802 (0.789–0.814) |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | last | 0.365 | 0.628 | 0.757 | 0.874 | 0.951 (0.945–0.957) | 0.907 (0.899–0.916) | 0.799 (0.788–0.811) |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | lowest val. loss | 0.438 | 0.719 | 0.846 | 0.930 | 0.947 (0.941–0.953) | 0.899 (0.891–0.908) | 0.799 (0.787–0.811) |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | last | 0.392 | 0.662 | 0.790 | 0.899 | 0.951 (0.945–0.957) | 0.900 (0.891–0.908) | 0.794 (0.783–0.805) |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | lowest val. loss | 0.438 | 0.714 | 0.840 | 0.927 | 0.950 (0.944–0.956) | 0.901 (0.892–0.910) | 0.804 (0.792–0.816) |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | last | 0.292 | 0.509 | 0.653 | 0.808 | 0.946 (0.939–0.953) | 0.906 (0.897–0.914) | 0.803 (0.791–0.814) |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | lowest val. loss | 0.435 | 0.718 | 0.847 | 0.928 | 0.950 (0.943–0.955) | 0.897 (0.889–0.906) | 0.800 (0.789–0.812) |
| 1e-3 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | last | 0.367 | 0.660 | 0.786 | 0.888 | 0.953 (0.947–0.959) | 0.909 (0.900–0.917) | 0.805 (0.795–0.816) |
| 1e-3 | cosine decay to zero | 0.1 | 0 | lowest val. loss | 0.439 | 0.718 | 0.839 | 0.929 | 0.949 (0.943–0.955) | 0.901 (0.892–0.909) | 0.802 (0.789–0.814) |
| 1e-3 | cosine decay to zero | 0.1 | 0 | last | 0.367 | 0.627 | 0.758 | 0.868 | 0.954 (0.949–0.960) | 0.909 (0.901–0.917) | 0.805 (0.794–0.816) |
| 1e-3 | cosine decay to zero | 0.1 | 0.3 | lowest val. loss | 0.438 | 0.719 | 0.846 | 0.930 | 0.947 (0.941–0.953) | 0.899 (0.891–0.908) | 0.799 (0.787–0.811) |
| 1e-3 | cosine decay to zero | 0.1 | 0.3 | last | 0.389 | 0.658 | 0.791 | 0.897 | 0.950 (0.944–0.955) | 0.901 (0.893–0.909) | 0.797 (0.785–0.808) |
| 1e-3 | cosine decay to zero | 0.5 | 0 | lowest val. loss | 0.438 | 0.714 | 0.840 | 0.927 | 0.950 (0.944–0.956) | 0.901 (0.892–0.910) | 0.804 (0.792–0.816) |
| 1e-3 | cosine decay to zero | 0.5 | 0 | last | 0.293 | 0.516 | 0.661 | 0.808 | 0.951 (0.945–0.958) | 0.903 (0.895–0.912) | 0.810 (0.799–0.821) |
| 1e-3 | cosine decay to zero | 0.5 | 0.3 | lowest val. loss | 0.435 | 0.718 | 0.847 | 0.928 | 0.950 (0.943–0.955) | 0.897 (0.889–0.906) | 0.800 (0.789–0.812) |
| 1e-3 | cosine decay to zero | 0.5 | 0.3 | last | 0.365 | 0.642 | 0.769 | 0.875 | 0.952 (0.946–0.958) | 0.899 (0.890–0.907) | 0.802 (0.789–0.813) |
| 3e-4 | constant rate | 0.1 | 0 | lowest val. loss | 0.433 | 0.707 | 0.835 | 0.928 | 0.948 (0.941–0.954) | 0.898 (0.890–0.907) | 0.806 (0.794–0.818) |
| 3e-4 | constant rate | 0.1 | 0 | last | 0.360 | 0.625 | 0.765 | 0.877 | 0.951 (0.946–0.957) | 0.902 (0.894–0.909) | 0.790 (0.778–0.802) |
| 3e-4 | constant rate | 0.1 | 0.3 | lowest val. loss | 0.439 | 0.719 | 0.845 | 0.927 | 0.946 (0.939–0.951) | 0.898 (0.890–0.906) | 0.804 (0.793–0.816) |
| 3e-4 | constant rate | 0.1 | 0.3 | last | 0.394 | 0.661 | 0.794 | 0.891 | 0.944 (0.937–0.950) | 0.900 (0.891–0.909) | 0.804 (0.793–0.815) |
| 3e-4 | constant rate | 0.5 | 0 | lowest val. loss | 0.432 | 0.707 | 0.836 | 0.928 | 0.949 (0.943–0.955) | 0.899 (0.890–0.908) | 0.805 (0.793–0.817) |
| 3e-4 | constant rate | 0.5 | 0 | last | 0.322 | 0.564 | 0.695 | 0.838 | 0.951 (0.945–0.958) | 0.905 (0.896–0.915) | 0.812 (0.800–0.823) |
| 3e-4 | constant rate | 0.5 | 0.3 | lowest val. loss | 0.440 | 0.720 | 0.846 | 0.929 | 0.946 (0.940–0.952) | 0.897 (0.888–0.906) | 0.803 (0.791–0.816) |
| 3e-4 | constant rate | 0.5 | 0.3 | last | 0.392 | 0.661 | 0.787 | 0.890 | 0.953 (0.947–0.959) | 0.905 (0.897–0.913) | 0.811 (0.798–0.823) |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | lowest val. loss | 0.433 | 0.707 | 0.835 | 0.928 | 0.948 (0.941–0.954) | 0.898 (0.890–0.907) | 0.806 (0.794–0.818) |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | last | 0.360 | 0.623 | 0.754 | 0.870 | 0.956 (0.950–0.961) | 0.903 (0.895–0.911) | 0.806 (0.795–0.817) |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | lowest val. loss | 0.439 | 0.719 | 0.845 | 0.927 | 0.946 (0.939–0.951) | 0.898 (0.890–0.906) | 0.804 (0.793–0.816) |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | last | 0.392 | 0.666 | 0.797 | 0.899 | 0.948 (0.942–0.954) | 0.902 (0.894–0.910) | 0.800 (0.789–0.811) |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | lowest val. loss | 0.432 | 0.707 | 0.836 | 0.928 | 0.949 (0.943–0.955) | 0.899 (0.890–0.908) | 0.805 (0.793–0.817) |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | last | 0.299 | 0.521 | 0.688 | 0.833 | 0.951 (0.944–0.957) | 0.903 (0.894–0.911) | 0.809 (0.798–0.820) |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | lowest val. loss | 0.440 | 0.720 | 0.846 | 0.929 | 0.946 (0.940–0.952) | 0.897 (0.888–0.906) | 0.803 (0.791–0.816) |
| 3e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | last | 0.371 | 0.653 | 0.786 | 0.893 | 0.948 (0.942–0.955) | 0.904 (0.895–0.912) | 0.793 (0.781–0.806) |
| 3e-4 | cosine decay to zero | 0.1 | 0 | lowest val. loss | 0.433 | 0.707 | 0.835 | 0.928 | 0.948 (0.941–0.954) | 0.898 (0.890–0.907) | 0.806 (0.794–0.818) |
| 3e-4 | cosine decay to zero | 0.1 | 0 | last | 0.357 | 0.626 | 0.752 | 0.863 | 0.955 (0.949–0.960) | 0.903 (0.895–0.912) | 0.807 (0.796–0.818) |
| 3e-4 | cosine decay to zero | 0.1 | 0.3 | lowest val. loss | 0.439 | 0.719 | 0.845 | 0.927 | 0.946 (0.939–0.951) | 0.898 (0.890–0.906) | 0.804 (0.793–0.816) |
| 3e-4 | cosine decay to zero | 0.1 | 0.3 | last | 0.388 | 0.664 | 0.796 | 0.898 | 0.949 (0.942–0.955) | 0.900 (0.892–0.909) | 0.802 (0.791–0.814) |
| 3e-4 | cosine decay to zero | 0.5 | 0 | lowest val. loss | 0.432 | 0.707 | 0.836 | 0.928 | 0.949 (0.943–0.955) | 0.899 (0.890–0.908) | 0.805 (0.793–0.817) |
| 3e-4 | cosine decay to zero | 0.5 | 0 | last | 0.313 | 0.526 | 0.683 | 0.831 | 0.957 (0.951–0.963) | 0.909 (0.901–0.917) | 0.805 (0.793–0.815) |
| 3e-4 | cosine decay to zero | 0.5 | 0.3 | lowest val. loss | 0.441 | 0.720 | 0.846 | 0.929 | 0.946 (0.940–0.952) | 0.897 (0.888–0.906) | 0.803 (0.791–0.816) |
| 3e-4 | cosine decay to zero | 0.5 | 0.3 | last | 0.370 | 0.650 | 0.782 | 0.892 | 0.946 (0.939–0.952) | 0.903 (0.895–0.911) | 0.789 (0.776–0.802) |
| 1e-4 | constant rate | 0.1 | 0 | lowest val. loss | 0.432 | 0.711 | 0.839 | 0.926 | 0.949 (0.943–0.955) | 0.898 (0.889–0.907) | 0.806 (0.794–0.818) |
| 1e-4 | constant rate | 0.1 | 0 | last | 0.353 | 0.622 | 0.749 | 0.861 | 0.948 (0.942–0.953) | 0.897 (0.888–0.905) | 0.801 (0.789–0.812) |
| 1e-4 | constant rate | 0.1 | 0.3 | lowest val. loss | 0.439 | 0.721 | 0.846 | 0.928 | 0.950 (0.944–0.956) | 0.898 (0.889–0.907) | 0.803 (0.792–0.815) |
| 1e-4 | constant rate | 0.1 | 0.3 | last | 0.387 | 0.665 | 0.797 | 0.900 | 0.951 (0.945–0.957) | 0.895 (0.886–0.903) | 0.810 (0.800–0.821) |
| 1e-4 | constant rate | 0.5 | 0 | lowest val. loss | 0.432 | 0.712 | 0.839 | 0.926 | 0.948 (0.942–0.954) | 0.898 (0.890–0.907) | 0.806 (0.794–0.818) |
| 1e-4 | constant rate | 0.5 | 0 | last | 0.329 | 0.604 | 0.739 | 0.858 | 0.956 (0.950–0.962) | 0.906 (0.897–0.914) | 0.806 (0.793–0.817) |
| 1e-4 | constant rate | 0.5 | 0.3 | lowest val. loss | 0.440 | 0.721 | 0.846 | 0.928 | 0.949 (0.943–0.955) | 0.898 (0.889–0.907) | 0.803 (0.793–0.815) |
| 1e-4 | constant rate | 0.5 | 0.3 | last | 0.386 | 0.663 | 0.787 | 0.898 | 0.946 (0.939–0.952) | 0.892 (0.883–0.900) | 0.793 (0.781–0.806) |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | lowest val. loss | 0.432 | 0.711 | 0.839 | 0.926 | 0.949 (0.943–0.955) | 0.898 (0.889–0.907) | 0.806 (0.794–0.818) |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0 | last | 0.349 | 0.614 | 0.736 | 0.858 | 0.951 (0.945–0.956) | 0.897 (0.888–0.905) | 0.794 (0.783–0.805) |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | lowest val. loss | 0.439 | 0.721 | 0.846 | 0.928 | 0.950 (0.944–0.956) | 0.898 (0.889–0.907) | 0.803 (0.792–0.815) |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.1 | 0.3 | last | 0.397 | 0.669 | 0.802 | 0.902 | 0.948 (0.941–0.954) | 0.896 (0.887–0.905) | 0.805 (0.793–0.817) |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | lowest val. loss | 0.432 | 0.712 | 0.839 | 0.926 | 0.948 (0.942–0.954) | 0.898 (0.890–0.907) | 0.806 (0.794–0.818) |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0 | last | 0.341 | 0.610 | 0.744 | 0.861 | 0.954 (0.947–0.959) | 0.900 (0.892–0.908) | 0.801 (0.788–0.812) |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | lowest val. loss | 0.440 | 0.721 | 0.846 | 0.928 | 0.949 (0.943–0.955) | 0.898 (0.889–0.907) | 0.803 (0.793–0.815) |
| 1e-4 | step decay (×0.1 after epochs 250 and 375) | 0.5 | 0.3 | last | 0.386 | 0.663 | 0.790 | 0.897 | 0.949 (0.943–0.955) | 0.893 (0.885–0.901) | 0.795 (0.783–0.807) |
| 1e-4 | cosine decay to zero | 0.1 | 0 | lowest val. loss | 0.432 | 0.711 | 0.839 | 0.926 | 0.949 (0.943–0.955) | 0.898 (0.889–0.907) | 0.806 (0.794–0.818) |
| 1e-4 | cosine decay to zero | 0.1 | 0 | last | 0.352 | 0.609 | 0.737 | 0.853 | 0.951 (0.945–0.957) | 0.903 (0.895–0.910) | 0.795 (0.783–0.805) |
| 1e-4 | cosine decay to zero | 0.1 | 0.3 | lowest val. loss | 0.439 | 0.721 | 0.846 | 0.928 | 0.950 (0.944–0.956) | 0.898 (0.889–0.907) | 0.803 (0.792–0.815) |
| 1e-4 | cosine decay to zero | 0.1 | 0.3 | last | 0.396 | 0.669 | 0.799 | 0.902 | 0.945 (0.938–0.951) | 0.897 (0.888–0.906) | 0.803 (0.791–0.814) |
| 1e-4 | cosine decay to zero | 0.5 | 0 | lowest val. loss | 0.432 | 0.712 | 0.839 | 0.926 | 0.948 (0.942–0.954) | 0.898 (0.890–0.907) | 0.806 (0.794–0.818) |
| 1e-4 | cosine decay to zero | 0.5 | 0 | last | 0.336 | 0.611 | 0.750 | 0.867 | 0.948 (0.942–0.954) | 0.900 (0.892–0.908) | 0.803 (0.791–0.815) |
| 1e-4 | cosine decay to zero | 0.5 | 0.3 | lowest val. loss | 0.440 | 0.721 | 0.846 | 0.928 | 0.949 (0.943–0.955) | 0.898 (0.889–0.907) | 0.804 (0.793–0.815) |
| 1e-4 | cosine decay to zero | 0.5 | 0.3 | last | 0.389 | 0.662 | 0.788 | 0.896 | 0.949 (0.943–0.955) | 0.893 (0.884–0.901) | 0.791 (0.779–0.803) |

## Figures

- `plots/loss_mlp_logx.png`
- `plots/top1_size_mlp_logx.png`
- `plots/loss_mlp_linx.png`
- `plots/top1_size_mlp_linx.png`
- `plots/loss_transformer_logx.png`
- `plots/top1_size_transformer_logx.png`
- `plots/loss_transformer_linx.png`
- `plots/top1_size_transformer_linx.png`
- `plots/top_recipes_logx.png`
- `plots/top_recipes_linx.png`
