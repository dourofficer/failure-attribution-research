#!/usr/bin/env bash
# Print the state of cp_learning_curve, read from the output folder only. Safe while script.sh runs.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
OUT=assets/experiments/c006_conformal_training_prm800k/cp_learning_curve
N=12
if [[ "${SMOKE:-0}" == 1 ]]; then OUT=$OUT/smoke; N=9; fi
if [[ ! -d "$OUT" ]]; then echo "not started ($OUT missing)"; exit 0; fi
for stage in ce report; do
  if [[ -f "$OUT/.$stage.done" ]]; then echo "$stage: done"; else echo "$stage: pending"; fi
done
echo "finished runs: $(find "$OUT" -mindepth 3 -maxdepth 3 -path '*/sweep/*' -name '*.json' ! -name '*.subset.json' 2>/dev/null | wc -l) of $N"
for log in "$OUT"/logs/*_shard*.log; do
  [[ -f "$log" ]] && echo "$(basename "$log"): $(tr '\r' '\n' < "$log" | grep -v '^$' | tail -n 1 | cut -c1-160)"
done
if [[ -f "$OUT/.failed" ]]; then echo "run: FAILED"
elif [[ -f "$OUT/.done" ]]; then echo "run: done"
else echo "run: in progress or not started"; fi
