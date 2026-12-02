#!/usr/bin/env bash
# Print the state of cp_grad_ratio_new_losses, read from the output folder only. Safe while script.sh runs.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
OUT=assets/experiments/c004_set_size_loss_revision/cp_grad_ratio_new_losses
[[ "${SMOKE:-0}" == 1 ]] && OUT=$OUT/smoke
if [[ ! -d "$OUT" ]]; then echo "not started ($OUT missing)"; exit 0; fi
for stage in train ratios; do
  if [[ -f "$OUT/.$stage.done" ]]; then echo "$stage: done"; else echo "$stage: pending"; fi
done
[[ -f "$OUT/logs/train.log" ]] && echo "train.log: $(tr '\r' '\n' < "$OUT/logs/train.log" | grep -v '^$' | tail -n 1 | cut -c1-110)"
if [[ -f "$OUT/.failed" ]]; then echo "run: FAILED"
elif [[ -f "$OUT/.done" ]]; then echo "run: done"
else echo "run: in progress or not started"; fi
