#!/usr/bin/env bash
# Print the state of cp_size_weight_grid_300ep for START=last|best (default last), read from the output folder only.
# Safe while script.sh runs. SMOKE=1 for the smoke outputs.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
START=${START:-best}
OUT=assets/experiments/c006_conformal_training_prm800k/cp_size_weight_grid_300ep
total=294
if [[ "${SMOKE:-0}" == 1 ]]; then OUT=$OUT/smoke; total=36; fi
OUT=$OUT/from_$START
if [[ ! -d "$OUT" ]]; then echo "not started ($OUT missing)"; exit 0; fi
for stage in train report; do
  if [[ -f "$OUT/.$stage.done" ]]; then echo "$stage: done"; else echo "$stage: pending"; fi
done
echo "finished runs: $(find "$OUT" -mindepth 3 -maxdepth 3 -name '*.json' 2>/dev/null | wc -l) of $total"
for log in "$OUT"/logs/train_shard*.log; do
  [[ -f "$log" ]] && echo "$(basename "$log"): $(tr '\r' '\n' < "$log" | grep -v '^$' | tail -n 1 | cut -c1-160)"
done
if [[ -f "$OUT/.failed" ]]; then echo "run: FAILED"
elif [[ -f "$OUT/.done" ]]; then echo "run: done"
else echo "run: in progress or not started"; fi
