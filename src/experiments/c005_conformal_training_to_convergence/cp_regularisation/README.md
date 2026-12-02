# cp_regularisation

Which regularisation keeps cross-entropy training stable, in campaign C005. The per-step MLP and the 1-layer Transformer memorise the 10,000 training traces: validation top-1 peaks early and then falls, and the validation set size is best after a few epochs and grows afterwards. Both scorers begin with `LayerNorm(Linear(4096 → 64))`, which holds most of their parameters, so weight decay on that layer is largely cancelled by the LayerNorm. This experiment measures how much each strategy reduces that drift.

**Runs.** Cross-entropy from scratch for 200 epochs with the settings of `cp_ce_converged`: raw 4,096-wide activations of Qwen3.5-9B layer 24, standardised; width 64, dropout 0.3, learning rate 1e-3 after a 2-epoch warm-up, batch 256, seed 0, all 10,000 training traces. Ten strategies × two scorers = 20 runs:
- the current settings (weight decay 0.1, constant learning rate), the reference;
- weight decay 0.5; weight decay 1.0;
- input dropout 0.3; input dropout 0.5; input noise 0.3;
- weight decay 0.5 + input dropout 0.3;
- cosine decay to zero; input dropout 0.3 + cosine; weight decay 0.5 + input dropout 0.3 + cosine.

Input dropout and input noise act only during training, on the standardised inputs, before the scorer, and never on padding (`input_dropout`, `input_noise` in `src/utils/cp_scorer.Standardized`). Cosine decay starts after the warm-up and reaches zero at the last step (`schedule: cosine` with `warmup_epochs`). Every run keeps the epoch of highest validation top-1, the best epoch by validation set size at each α, the last epoch, and the validation loss of every epoch.

**Report** (`results.md`, `results.json`). For every run: validation top-1 (peak and its epoch, last epoch, mean and standard deviation over the last 50 epochs, drop from the peak to that mean); validation relative set size at α 0.05, 0.1 and 0.2 (minimum and its epoch, last epoch, last-50 mean and standard deviation, rise from the minimum to that mean); training and validation loss at the best-top-1 epoch and over the last 50 epochs, and their gap; and test relative set size, coverage and top-1 at the best-top-1 checkpoint and at the last epoch, at each α. Per scorer, a ranking table orders the strategies by the rise of validation set size at α 0.1 (smallest first), with the last-50 standard deviation beside it. Figures: `plots/curves_<scorer>.png` (training loss, validation loss on the same log axis, validation top-1, validation set size at α 0.1; one point per epoch, one line per strategy: one colour per regulariser, dashed for cosine decay) and `plots/set_size_other_alphas.png`.

**Code.** `report.py` (tests in `tests/`); training is `src/utils/cp_runs.py` + `src/utils/cp_train.py`. Run with `bash scripts/experiments/c005_conformal_training_to_convergence/cp_regularisation/script.sh` (`SMOKE=1` for the rehearsal; `GPUS`, `PROCS_PER_GPU` as in `cp_ce_converged`).
